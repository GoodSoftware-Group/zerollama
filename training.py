#!/usr/bin/env python3
"""
GPU training worker logic (PyTorch / Transformers / PEFT).

Why this file is a *library* today:
  - Ollama's Go daemon is the only process that should listen on public ports for training
    (HTTP /api/train/* and TCP :9500). That keeps auth, logging, and versioning in one place.
  - Go embeds CPython (``x/trainingworker/pyembed``) and imports this module in-process—no
    separate training subprocess, gRPC, or Unix socket for control plane IPC.

What still lives here:
  - Job queue, WorkerState, load/train/run_script paths, and optional idle GPU unload
    (TRAINING_WORKER_IDLE_UNLOAD_SEC).
  - run_script for Wan T2V (scripts/video/wan_video_generate.py): same queue as train so only one
    GPU-heavy subprocess runs; python_bin/WAN_VENV avoid running Wan inside embed CPython.

Protocol notes:
  - Historical deployments spoke JSON + newlines over TCP directly to a Python listener; that
    wire format is now implemented in Go (``x/trainingworker``) for backward compatibility.
  - Internal Go↔Python uses the Python C API and a small bootstrap script; see docs/design/training/gpu-training.md.

Environment:
  - TRAINING_WORKER_IDLE_UNLOAD_SEC (default 300): after each train job, unload the cached
    model from GPU if no new train job starts within this many seconds. Set to 0 to disable.
    Why: reclaim VRAM between sparse training sessions without paying full reload every request.
"""

import os
import sys
import json
import socket
import signal
import traceback
import subprocess
import re
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field, asdict
from enum import Enum
from collections import deque
import threading
import time
from queue import Queue, Empty
from datetime import datetime

# Heavy ML imports are deferred so embed CPython can start the job queue for
# video run_script (Wan/LTX/H3) without torch in the system interpreter.
# Train jobs call _ensure_training_stack() before touching these names.
torch = None  # type: ignore[assignment]
AutoModelForCausalLM = None  # type: ignore[assignment]
AutoTokenizer = None  # type: ignore[assignment]
TrainingArguments = None  # type: ignore[assignment]
Trainer = None  # type: ignore[assignment]
Dataset = None  # type: ignore[assignment]
LoraConfig = None  # type: ignore[assignment]
get_peft_model = None  # type: ignore[assignment]
TaskType = None  # type: ignore[assignment]
prepare_model_for_kbit_training = None  # type: ignore[assignment]
HAS_BNB = False
_TRAINING_STACK_READY = False


# Video stubs under 1 KiB are not clips. Audio matches the music writer, which rejects under 44 bytes.
_MIN_VIDEO_ARTIFACT_BYTES = 1024
_MIN_AUDIO_ARTIFACT_BYTES = 44
_AUDIO_ARTIFACT_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}


def _min_artifact_bytes(path: str) -> int:
    ext = os.path.splitext(path)[1].lower()
    if ext in _AUDIO_ARTIFACT_EXTS:
        return _MIN_AUDIO_ARTIFACT_BYTES
    return _MIN_VIDEO_ARTIFACT_BYTES


def run_script_artifact_ready(path: Optional[str]) -> Optional[str]:
    """Return path only when it is a real media file. Empty files and directories are not done."""
    if not path:
        return None
    try:
        if os.path.isfile(path) and os.path.getsize(path) >= _min_artifact_bytes(path):
            return str(path)
    except OSError:
        return None
    return None


def _ensure_training_stack() -> None:
    """Import torch/transformers/peft once. Required for train jobs, not run_script."""
    global torch, AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    global Dataset, LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
    global HAS_BNB, _TRAINING_STACK_READY
    if _TRAINING_STACK_READY:
        return
    try:
        import torch as _torch
        from transformers import (
            AutoModelForCausalLM as _AutoModelForCausalLM,
            AutoTokenizer as _AutoTokenizer,
            TrainingArguments as _TrainingArguments,
            Trainer as _Trainer,
        )
        from datasets import Dataset as _Dataset
        from peft import (
            LoraConfig as _LoraConfig,
            get_peft_model as _get_peft_model,
            TaskType as _TaskType,
            prepare_model_for_kbit_training as _prepare_model_for_kbit_training,
        )
    except ImportError as e:
        raise RuntimeError(
            "embedded training stack missing (torch/transformers/peft/datasets); "
            "install into the embed interpreter, or use run_script video jobs only"
        ) from e
    torch = _torch
    AutoModelForCausalLM = _AutoModelForCausalLM
    AutoTokenizer = _AutoTokenizer
    TrainingArguments = _TrainingArguments
    Trainer = _Trainer
    Dataset = _Dataset
    LoraConfig = _LoraConfig
    get_peft_model = _get_peft_model
    TaskType = _TaskType
    prepare_model_for_kbit_training = _prepare_model_for_kbit_training
    try:
        import bitsandbytes as bnb  # noqa: F401
        HAS_BNB = True
    except ImportError:
        HAS_BNB = False
    _TRAINING_STACK_READY = True


def _mps_available() -> bool:
    if torch is None:
        return False
    mps = getattr(torch.backends, "mps", None)
    return mps is not None and mps.is_available()


def _pick_device() -> str:
    if torch is None:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available():
        return "mps"
    return "cpu"


def _empty_device_cache() -> None:
    if torch is None:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif _mps_available():
        torch.mps.empty_cache()


def _is_cuda_oom(exc: BaseException) -> bool:
    """True if exception indicates GPU OOM (PyTorch or driver message)."""
    if torch is not None:
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda out of memory" in msg


def _parse_idle_unload_sec() -> int:
    """Seconds after last train request completes before auto-unloading model; 0 = disabled."""
    raw = os.environ.get("TRAINING_WORKER_IDLE_UNLOAD_SEC", "300")
    try:
        return int(str(raw).strip())
    except ValueError:
        return 300


IDLE_UNLOAD_SEC = _parse_idle_unload_sec()


# ============================================================================
# Job Queue System
# ============================================================================

class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: str
    cmd: str  # "train", "run_script", or "grpo"
    data: Dict[str, Any]
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0
    progress_message: str = ""
    # T3: structured loss / tok/s / VRAM (also mirrored into progress_message).
    progress_metrics: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    submitted_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    client_id: Optional[str] = None  # Track which client submitted
    
    def to_dict(self) -> Dict[str, Any]:
        d = {
            "id": self.id,
            "cmd": self.cmd,
            "status": self.status.value,
            "progress": self.progress,
            "progress_message": self.progress_message,
            "result": self.result,
            "error": self.error,
            "submitted_at": self.submitted_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }
        if self.progress_metrics:
            d["metrics"] = self.progress_metrics
        # Surface model/size on run_script jobs so bootstrap → OpenAI GET /v1/videos can echo
        # the client's model name without parsing env blobs in Go.
        if self.cmd == "run_script":
            for key in ("video_model", "video_size"):
                if self.data.get(key):
                    d[key] = self.data[key]
        return d


class JobQueue:
    """Thread-safe job queue with status tracking"""
    
    def __init__(self, max_history: int = 100):
        self._queue: deque[Job] = deque()
        self._jobs: Dict[str, Job] = {}  # All jobs by ID
        self._lock = threading.RLock()
        self._current_job: Optional[Job] = None
        self._max_history = max_history
        self._job_available = threading.Event()
        
    def submit(self, cmd: str, data: Dict[str, Any], client_id: Optional[str] = None) -> str:
        """Submit a job to the queue, returns job_id"""
        with self._lock:
            job_id = str(uuid.uuid4())[:8]  # Short ID for readability
            job_kwargs: Dict[str, Any] = {}
            # Go stamps submitted_at at POST time so 202 created_at matches later polls.
            if submitted_at := data.get("submitted_at"):
                job_kwargs["submitted_at"] = str(submitted_at)
            job = Job(
                id=job_id,
                cmd=cmd,
                data=data,
                client_id=client_id,
                **job_kwargs,
            )
            self._queue.append(job)
            self._jobs[job_id] = job
            self._job_available.set()
            self._cleanup_old_jobs()
            print(f"WORKER: Job {job_id} queued ({cmd}), queue size: {len(self._queue)}", flush=True)
            return job_id
    
    def get_next(self, timeout: float = 1.0) -> Optional[Job]:
        """Get next job from queue (blocks until available or timeout)"""
        if self._job_available.wait(timeout=timeout):
            with self._lock:
                if self._queue:
                    job = self._queue.popleft()
                    job.status = JobStatus.RUNNING
                    job.started_at = datetime.utcnow().isoformat()
                    self._current_job = job
                    if not self._queue:
                        self._job_available.clear()
                    return job
        return None
    
    def complete_job(self, job_id: str, result: Dict[str, Any]):
        """Mark job as completed with result.

        Idempotent: once COMPLETED (including early complete on TRAINING_COMPLETE),
        later complete_job calls from run_local_script return are no-ops so we keep
        the first result that already has output_path.
        """
        with self._lock:
            if job_id in self._jobs:
                job = self._jobs[job_id]
                if job.status == JobStatus.COMPLETED:
                    return
                job.status = JobStatus.COMPLETED
                job.result = result
                job.progress = 100.0
                job.completed_at = datetime.utcnow().isoformat()
                if self._current_job and self._current_job.id == job_id:
                    self._current_job = None
                print(f"WORKER: Job {job_id} completed", flush=True)
    
    def fail_job(self, job_id: str, error: str):
        """Mark job as failed with error.

        WHY ignore after COMPLETED: run_script may early-complete on TRAINING_COMPLETE
        then SIGKILL the child to skip mmgp teardown; a non-zero exit must not flip
        a successful video job to failed (clients already polling /content).
        """
        with self._lock:
            if job_id in self._jobs:
                job = self._jobs[job_id]
                if job.status == JobStatus.COMPLETED:
                    print(
                        f"WORKER: ignoring fail for already-completed job {job_id}: {error}",
                        flush=True,
                    )
                    return
                job.status = JobStatus.FAILED
                job.error = error
                job.completed_at = datetime.utcnow().isoformat()
                if self._current_job and self._current_job.id == job_id:
                    self._current_job = None
                print(f"WORKER: Job {job_id} failed: {error}", flush=True)
    
    def update_progress(
        self,
        job_id: str,
        progress: float,
        message: str = "",
        metrics: Optional[Dict[str, Any]] = None,
    ):
        """Update job progress (optional T3 metrics blob)."""
        with self._lock:
            if job_id in self._jobs:
                job = self._jobs[job_id]
                job.progress = progress
                job.progress_message = message
                if metrics is not None:
                    job.progress_metrics = dict(metrics)
    
    def cancel_job(self, job_id: str) -> bool:
        """Cancel a pending job (cannot cancel running jobs)"""
        with self._lock:
            if job_id in self._jobs:
                job = self._jobs[job_id]
                if job.status == JobStatus.PENDING:
                    job.status = JobStatus.CANCELLED
                    job.completed_at = datetime.utcnow().isoformat()
                    # Remove from queue
                    self._queue = deque(j for j in self._queue if j.id != job_id)
                    if not self._queue:
                        self._job_available.clear()
                    print(f"WORKER: Job {job_id} cancelled", flush=True)
                    return True
        return False
    
    def get_job(self, job_id: str) -> Optional[Job]:
        """Get job by ID"""
        with self._lock:
            return self._jobs.get(job_id)
    
    def get_current_job(self) -> Optional[Job]:
        """Get currently running job"""
        with self._lock:
            return self._current_job
    
    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List recent jobs"""
        with self._lock:
            jobs = list(self._jobs.values())
            # Sort by submitted_at descending
            jobs.sort(key=lambda j: j.submitted_at, reverse=True)
            return [j.to_dict() for j in jobs[:limit]]
    
    def get_queue_status(self) -> Dict[str, Any]:
        """Get queue statistics"""
        with self._lock:
            pending = sum(1 for j in self._jobs.values() if j.status == JobStatus.PENDING)
            running = sum(1 for j in self._jobs.values() if j.status == JobStatus.RUNNING)
            completed = sum(1 for j in self._jobs.values() if j.status == JobStatus.COMPLETED)
            failed = sum(1 for j in self._jobs.values() if j.status == JobStatus.FAILED)
            return {
                "queue_length": len(self._queue),
                "pending": pending,
                "running": running,
                "completed": completed,
                "failed": failed,
                "current_job_id": self._current_job.id if self._current_job else None,
            }
    
    def _cleanup_old_jobs(self):
        """Remove old completed/failed jobs to limit memory"""
        with self._lock:
            if len(self._jobs) > self._max_history * 2:
                # Keep only recent jobs
                jobs = list(self._jobs.values())
                jobs.sort(key=lambda j: j.submitted_at, reverse=True)
                # Keep pending, running, and recent completed
                keep_jobs = {}
                for job in jobs:
                    if job.status in (JobStatus.PENDING, JobStatus.RUNNING):
                        keep_jobs[job.id] = job
                    elif len(keep_jobs) < self._max_history:
                        keep_jobs[job.id] = job
                self._jobs = keep_jobs


# Global job queue
JOB_QUEUE = JobQueue()


# ============================================================================
# Worker State
# ============================================================================

# Global state (persisted across requests)
class WorkerState:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.current_model_name: Optional[str] = None
        self.device = _pick_device()
        self.socket_path: Optional[str] = None
        self.running = True
        self.client_socket = None  # For sending progress updates (legacy)
        self.current_job_id: Optional[str] = None  # Current job being processed
        self._clients: Dict[str, socket.socket] = {}  # Connected clients by ID
        self._clients_lock = threading.Lock()
        self.training_active = False  # True while process_training_request holds the model for training
        self._idle_unload_lock = threading.RLock()
        self._idle_unload_timer: Optional[threading.Timer] = None
        
    def register_client(self, client_id: str, sock: socket.socket):
        """Register a connected client"""
        with self._clients_lock:
            self._clients[client_id] = sock
            
    def unregister_client(self, client_id: str):
        """Unregister a client"""
        with self._clients_lock:
            self._clients.pop(client_id, None)
            
    def get_client_socket(self, client_id: str) -> Optional[socket.socket]:
        """Get socket for a client"""
        with self._clients_lock:
            return self._clients.get(client_id)
    
    def broadcast_to_job_owner(self, job: Job, message: Dict[str, Any]):
        """Send message to the client that submitted the job"""
        if job.client_id:
            sock = self.get_client_socket(job.client_id)
            if sock:
                try:
                    sock.sendall((json.dumps(message) + "\n").encode())
                except:
                    pass  # Client may have disconnected

    def _prepare_vram_relief_wait(self) -> None:
        """Register the sync primitive BEFORE firing the OOM notification.

        Must be called before _notify_cuda_oom so that the ack from Go cannot
        arrive (and be lost) before _wait_vram_relief_after_oom sets up its wait.
        Subclasses store a threading.Event here; base class is a no-op.
        """

    def _notify_cuda_oom(self, exc: BaseException, phase: str = "") -> None:
        """Notify the external coordinator (Go) that a CUDA OOM occurred."""
        _ = (exc, phase)

    def _wait_vram_relief_after_oom(self) -> None:
        """Block until the external coordinator signals that VRAM has been freed.

        Uses the event registered by _prepare_vram_relief_wait; must not re-create
        the event here to avoid a lost-wakeup if the ack already arrived.
        """

    def cancel_idle_unload_timer(self) -> None:
        """Cancel any pending idle-unload timer (call before starting training)."""
        with self._idle_unload_lock:
            if self._idle_unload_timer is not None:
                self._idle_unload_timer.cancel()
                self._idle_unload_timer = None

    def unload_model(self, reason: str = "manual") -> bool:
        """Unload cached model from GPU. Cancels idle timer. Returns True if a model was unloaded."""
        with self._idle_unload_lock:
            if self._idle_unload_timer is not None:
                self._idle_unload_timer.cancel()
                self._idle_unload_timer = None
            if self.model is None:
                return False
            del self.model
            self.model = None
            self.current_model_name = None
        _empty_device_cache()
        print(f"WORKER: Model unloaded ({reason})", flush=True)
        return True

    def schedule_idle_unload(self) -> None:
        """After training finishes, schedule auto-unload if enabled and a model remains loaded."""
        if IDLE_UNLOAD_SEC <= 0:
            return

        def fire() -> None:
            unloaded = False
            with self._idle_unload_lock:
                self._idle_unload_timer = None
                if self.training_active or self.model is None:
                    return
                del self.model
                self.model = None
                self.current_model_name = None
                unloaded = True
            if unloaded:
                _empty_device_cache()
                print(
                    f"WORKER: Model unloaded (idle, {IDLE_UNLOAD_SEC}s since last train)",
                    flush=True,
                )

        with self._idle_unload_lock:
            if self._idle_unload_timer is not None:
                self._idle_unload_timer.cancel()
                self._idle_unload_timer = None
            if self.model is None or self.training_active:
                return
            t = threading.Timer(IDLE_UNLOAD_SEC, fire)
            t.daemon = True
            self._idle_unload_timer = t
            t.start()

    def load_model(
        self,
        model_name: str,
        use_lora: bool = True,
        use_qlora: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        _oom_retry: bool = False,
        attn_implementation: Optional[str] = None,
        lora_request: Optional[Dict[str, Any]] = None,
    ):
        """Load model and tokenizer (only if different from current)"""
        if self.current_model_name == model_name and self.model is not None:
            # Reuse only when attention impl matches (FA path needs a reload).
            cur = getattr(self, "_attn_implementation", None)
            if cur == attn_implementation:
                print(f"WORKER: Model {model_name} already loaded, reusing", flush=True)
                return True

        _ensure_training_stack()
        if self.device == "cpu" and torch is not None and torch.cuda.is_available():
            # Worker started without torch; refresh device once the stack is present.
            self.device = _pick_device()

        if use_qlora and self.device != "cuda":
            print(
                "WORKER ERROR: QLoRA requires CUDA (bitsandbytes); use use_lora without use_qlora on Apple Silicon",
                flush=True,
            )
            return False

        print(f"WORKER: Loading model {model_name}...", flush=True)

        try:
            # Cleanup previous model
            if self.model is not None:
                del self.model
                _empty_device_cache()

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True,
                padding_side="right"
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Quantization config for QLoRA (CUDA only)
            bnb_config = None
            if use_qlora and HAS_BNB:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )

            load_kwargs: Dict[str, Any] = {
                "trust_remote_code": True,
                "quantization_config": bnb_config,
            }
            if self.device == "cuda":
                load_kwargs["torch_dtype"] = torch.bfloat16
                load_kwargs["device_map"] = "auto"
            else:
                load_kwargs["torch_dtype"] = torch.float32

            if attn_implementation:
                load_kwargs["attn_implementation"] = attn_implementation

            self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
            if self.device == "mps":
                self.model = self.model.to(self.device)

            # Prepare for LoRA if needed
            if use_lora or use_qlora:
                if use_qlora:
                    self.model = prepare_model_for_kbit_training(self.model)

                from training_optim import build_lora_kwargs

                lora_kw = build_lora_kwargs(
                    lora_request or {},
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                )
                lora_config = LoraConfig(task_type=TaskType.CAUSAL_LM, **lora_kw)
                self.model = get_peft_model(self.model, lora_config)
                self.model.print_trainable_parameters()

            self.current_model_name = model_name
            self._attn_implementation = attn_implementation
            print(
                f"WORKER: Model {model_name} loaded successfully on {self.device}"
                + (f" (attn={attn_implementation})" if attn_implementation else ""),
                flush=True,
            )
            return True

        except Exception as e:
            print(f"WORKER ERROR: Failed to load model: {e}", flush=True)
            traceback.print_exc()
            if _is_cuda_oom(e) and not _oom_retry:
                self._prepare_vram_relief_wait()
                self._notify_cuda_oom(e, "load_model")
                self._wait_vram_relief_after_oom()
                _empty_device_cache()
                return self.load_model(
                    model_name,
                    use_lora,
                    use_qlora,
                    lora_rank,
                    lora_alpha,
                    _oom_retry=True,
                    attn_implementation=attn_implementation,
                    lora_request=lora_request,
                )
            return False
            
    def send_progress(
        self,
        progress: float,
        message: str = "",
        metrics: Optional[Dict[str, Any]] = None,
    ):
        """Send progress update to client (legacy) and update job queue.

        ``metrics`` (T3): optional ``loss``, ``tokens_per_sec``, ``vram``, …
        """
        # Update job queue progress
        if self.current_job_id:
            JOB_QUEUE.update_progress(
                self.current_job_id, progress, message, metrics=metrics
            )
            # Send to job owner
            job = JOB_QUEUE.get_job(self.current_job_id)
            if job:
                payload: Dict[str, Any] = {
                    "type": "progress",
                    "job_id": self.current_job_id,
                    "progress": progress,
                    "message": message,
                }
                if metrics:
                    payload["metrics"] = metrics
                self.broadcast_to_job_owner(job, payload)
        
        # Legacy: direct socket (for backward compatibility)
        if self.client_socket:
            try:
                response: Dict[str, Any] = {
                    "type": "progress",
                    "progress": progress,
                    "message": message,
                }
                if metrics:
                    response["metrics"] = metrics
                self.client_socket.sendall((json.dumps(response) + "\n").encode())
            except Exception:
                pass  # Client may have disconnected

STATE = WorkerState()


# ============================================================================
# Job Processor Thread
# ============================================================================

def job_processor():
    """Background thread that processes jobs from the queue"""
    print("WORKER: Job processor thread started", flush=True)
    
    while STATE.running:
        try:
            job = JOB_QUEUE.get_next(timeout=1.0)
            if job is None:
                continue
                
            print(f"WORKER: Processing job {job.id} ({job.cmd})", flush=True)
            STATE.current_job_id = job.id
            
            try:
                if job.cmd == "train":
                    result = process_training_request(job.data)
                elif job.cmd == "grpo":
                    from training_grpo import process_grpo_request

                    # WHY training_active for GRPO: same OccupiesGPU / BLOCK_INFERENCE
                    # signal as SFT — RL steps hold the GPU; chat must defer (T6).
                    # WHY set here (not inside training_grpo): avoid clearing the flag
                    # before this worker finishes the job.
                    STATE.training_active = True
                    try:
                        result = process_grpo_request(job.data)
                    finally:
                        STATE.training_active = False
                        _empty_device_cache()
                elif job.cmd == "run_script":
                    # Expand {job_id} here (not at submit): Python uuid is assigned at queue time.
                    # All env string values (WAN_OUTPUT_PATH, MUSIC3_OUTPUT_PATH, LTX_*, …).
                    data = _expand_run_script_job_id(job.data, job.id)
                    # WHY training_active during run_script: Go OccupiesGPU / BLOCK_INFERENCE
                    # keys off training_active + queue.running. Wan is a long child process;
                    # without this flag, health TTL gaps can resume chat mid-DiT.
                    STATE.training_active = True
                    try:
                        result = run_local_script(data)
                    finally:
                        STATE.training_active = False
                        _empty_device_cache()
                else:
                    result = {"status": "error", "error": f"Unknown job command: {job.cmd}"}
                
                if result.get("status") == "ok":
                    JOB_QUEUE.complete_job(job.id, result)
                    # Notify client
                    STATE.broadcast_to_job_owner(job, {
                        "type": "job_completed",
                        "job_id": job.id,
                        "result": result
                    })
                else:
                    JOB_QUEUE.fail_job(job.id, result.get("error", "Unknown error"))
                    STATE.broadcast_to_job_owner(job, {
                        "type": "job_failed",
                        "job_id": job.id,
                        "error": result.get("error", "Unknown error")
                    })
                    
            except Exception as e:
                traceback.print_exc()
                if _is_cuda_oom(e):
                    # Same hook sequence as load_model: register wait → notify Go → wait for ack
                    # so inference VRAM is actually freed before we fail the job and continue.
                    STATE._prepare_vram_relief_wait()
                    STATE._notify_cuda_oom(e, "job_processor")
                    STATE._wait_vram_relief_after_oom()
                    _empty_device_cache()
                JOB_QUEUE.fail_job(job.id, str(e))
                STATE.broadcast_to_job_owner(job, {
                    "type": "job_failed",
                    "job_id": job.id,
                    "error": str(e)
                })
            finally:
                STATE.current_job_id = None
                
        except Exception as e:
            print(f"WORKER: Job processor error: {e}", flush=True)
            traceback.print_exc()
            time.sleep(1)
    
    print("WORKER: Job processor thread stopped", flush=True)


def process_training_request(request: Dict[str, Any]) -> Dict[str, Any]:
    """Process a training request"""
    _ensure_training_stack()
    STATE.cancel_idle_unload_timer()
    STATE.training_active = True
    try:
        try:
            # Extract parameters
            model_name = request.get("model_name", "Qwen/Qwen2.5-0.5B-Instruct")
            output_dir = request.get("output_dir", "/tmp/training_output")
            training_data = request.get("training_data", [])  # List of {"prompt": ..., "response": ...}
            num_epochs = request.get("num_epochs", 3)
            batch_size = request.get("batch_size", 4)
            learning_rate = request.get("learning_rate", 2e-4)
            use_lora = request.get("use_lora", True)
            use_qlora = request.get("use_qlora", False)
            lora_rank = request.get("lora_rank", 16)
            lora_alpha = request.get("lora_alpha", 32.0)

            # Ensure output directory exists
            Path(output_dir).mkdir(parents=True, exist_ok=True)

            if use_qlora and STATE.device != "cuda":
                return {
                    "status": "error",
                    "error": "QLoRA requires CUDA (bitsandbytes); use use_lora without use_qlora on Apple Silicon",
                }

            # Load model (reuses if same model)
            STATE.send_progress(5.0, "Loading model...")
            # T9: auto-enable FA2 cu_seqlens when flash-attn is installed unless explicitly off.
            if "padding_free_flash_attn" in request:
                flash_kw = bool(request.get("padding_free_flash_attn"))
            else:
                flash_kw = False
                try:
                    from transformers.utils import is_flash_attn_2_available

                    flash_kw = bool(is_flash_attn_2_available())
                except Exception:
                    flash_kw = False
            attn_impl = None
            if flash_kw:
                # Document-isolated flattening needs FA2 + cu_seqlens from the collator.
                try:
                    from transformers.utils import is_flash_attn_2_available

                    if not is_flash_attn_2_available():
                        return {
                            "status": "error",
                            "error": (
                                "padding_free_flash_attn=true requires flash-attn "
                                "(pip install flash-attn in .venv-training); "
                                "or omit the flag / set false to use SDPA + position_ids flattening"
                            ),
                        }
                except Exception:
                    return {
                        "status": "error",
                        "error": (
                            "padding_free_flash_attn=true requires transformers "
                            "flash-attn helpers + flash-attn package"
                        ),
                    }
                attn_impl = "flash_attention_2"
            if not STATE.load_model(
                model_name,
                use_lora,
                use_qlora,
                lora_rank,
                lora_alpha,
                attn_implementation=attn_impl,
                lora_request=request,
            ):
                return {"status": "error", "error": "Failed to load model"}

            STATE.send_progress(20.0, "Preparing dataset...")

            # T8: chat-template–aware SFT (not hardcoded Alpaca). See training_format.py.
            # Why: train on ### Instruction then serve ChatML/Llama templates → poor transfer.
            from training_format import format_sft_corpus, resolve_format_mode
            from training_optim import (
                resolve_completion_only_loss,
                resolve_dataloader_pin_memory,
                resolve_gradient_accumulation_steps,
                resolve_gradient_checkpointing,
                resolve_optim,
                resolve_seed,
                resolve_torch_compile,
            )
            from training_labels import (
                tokenize_and_pack_completion_only,
                tokenize_completion_only_corpus,
            )

            fmt_mode = resolve_format_mode(request, STATE.tokenizer)
            completion_only = resolve_completion_only_loss(request)
            # max_length default 2048 (was 512); pad in collator only when padding_free=false.
            max_length = int(request.get("max_length", 2048) or 2048)
            if max_length < 64:
                max_length = 64
            from training_collate import (
                build_sft_collator,
                resolve_packing,
                resolve_padding_free,
            )
            from training_pack import packing_stats, tokenize_and_pack

            packing = resolve_packing(request)
            padding_free = resolve_padding_free(request)
            if flash_kw and not padding_free:
                return {
                    "status": "error",
                    "error": "padding_free_flash_attn requires padding_free=true",
                }

            if packing:
                from datasets import Dataset as HFDataset

                # T9: when completion_only, pack labeled rows so prompt -100 survives
                # concat. modelfile cannot split prompt/response → fall back to
                # full-token labels (same as unpacked modelfile path).
                if completion_only and fmt_mode != "modelfile":
                    packed = tokenize_and_pack_completion_only(
                        training_data,
                        STATE.tokenizer,
                        max_length=max_length,
                        mode=fmt_mode,
                        request=request,
                    )
                    stats = packing_stats(len(training_data), packed)
                    tokenized = HFDataset.from_dict(packed)
                    STATE.send_progress(
                        25.0,
                        f"Dataset ready (format={fmt_mode}, packing=on, "
                        f"completion_only=true, padding_free={str(padding_free).lower()}, "
                        f"max_length={max_length}, samples={stats['samples_in']}→"
                        f"{stats['blocks_out']} blocks, ~{stats['pack_ratio']:.1f}x)",
                    )
                else:
                    texts = format_sft_corpus(
                        training_data, tokenizer=STATE.tokenizer, request=request
                    )
                    packed = tokenize_and_pack(texts, STATE.tokenizer, max_length)
                    stats = packing_stats(len(texts), packed)
                    tokenized = HFDataset.from_dict(packed)
                    if completion_only and fmt_mode == "modelfile":
                        STATE.send_progress(
                            24.0,
                            "Note: packing=on + format=modelfile skips "
                            "completion_only_loss (no prompt/response split)",
                        )
                    STATE.send_progress(
                        25.0,
                        f"Dataset ready (format={fmt_mode}, packing=on, "
                        f"padding_free={str(padding_free).lower()}, "
                        f"max_length={max_length}, samples={stats['samples_in']}→"
                        f"{stats['blocks_out']} blocks, ~{stats['pack_ratio']:.1f}x)",
                    )
            elif completion_only and fmt_mode != "modelfile":
                from datasets import Dataset as HFDataset

                labeled = tokenize_completion_only_corpus(
                    training_data,
                    STATE.tokenizer,
                    max_length=max_length,
                    mode=fmt_mode,
                    request=request,
                )
                tokenized = HFDataset.from_dict(labeled)
                STATE.send_progress(
                    25.0,
                    f"Dataset ready (format={fmt_mode}, packing=off, "
                    f"completion_only=true, padding_free={str(padding_free).lower()}, "
                    f"max_length={max_length}, n={len(training_data)})",
                )
            else:
                texts = format_sft_corpus(
                    training_data, tokenizer=STATE.tokenizer, request=request
                )

                def tokenize_fn(examples):
                    return STATE.tokenizer(
                        examples["text"],
                        truncation=True,
                        max_length=max_length,
                        padding=False,
                    )

                map_kw: Dict[str, Any] = {"batched": True, "remove_columns": ["text"]}
                num_proc = int(request.get("dataset_num_proc", 0) or 0)
                if num_proc > 1:
                    map_kw["num_proc"] = num_proc
                dataset = Dataset.from_dict({"text": texts})
                tokenized = dataset.map(tokenize_fn, **map_kw)
                STATE.send_progress(
                    25.0,
                    f"Dataset ready (format={fmt_mode}, packing=off, "
                    f"padding_free={str(padding_free).lower()}, "
                    f"max_length={max_length}, n={len(texts)})",
                )

            STATE.send_progress(30.0, "Starting training...")

            grad_ckpt = resolve_gradient_checkpointing(request, device=STATE.device)
            if grad_ckpt and STATE.model is not None:
                try:
                    STATE.model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    STATE.model.gradient_checkpointing_enable()
                except Exception as e:
                    print(f"WORKER: gradient_checkpointing skipped: {e}", flush=True)
                    grad_ckpt = False

            if resolve_torch_compile(request) and STATE.model is not None:
                try:
                    STATE.model = torch.compile(STATE.model)  # type: ignore[assignment]
                    print("WORKER: torch.compile enabled", flush=True)
                except Exception as e:
                    print(f"WORKER: torch.compile skipped: {e}", flush=True)

            seed = resolve_seed(request)
            optim_name = resolve_optim(
                request, use_qlora=use_qlora, device=STATE.device
            )
            gas = resolve_gradient_accumulation_steps(request)
            pin_mem = resolve_dataloader_pin_memory(request, device=STATE.device)

            # Training arguments (T9 stock / Unsloth-inspired defaults)
            ta_kwargs: Dict[str, Any] = {
                "output_dir": output_dir,
                "num_train_epochs": num_epochs,
                "per_device_train_batch_size": batch_size,
                "gradient_accumulation_steps": gas,
                "learning_rate": learning_rate,
                "weight_decay": 0.01,
                "warmup_ratio": float(request.get("warmup_ratio", 0.1) or 0.1),
                "logging_steps": int(request.get("logging_steps", 10) or 10),
                "save_strategy": str(request.get("save_strategy", "epoch") or "epoch"),
                "bf16": STATE.device == "cuda",
                "report_to": "none",
                "optim": optim_name,
                "lr_scheduler_type": str(
                    request.get("lr_scheduler_type", "cosine") or "cosine"
                ),
                "max_grad_norm": float(request.get("max_grad_norm", 0.3) or 0.3),
                # Keep position_ids / flattening fields for padding-free collator.
                "remove_unused_columns": False,
                "dataloader_pin_memory": pin_mem,
                "gradient_checkpointing": grad_ckpt,
            }
            if seed is not None:
                ta_kwargs["seed"] = seed
            if request.get("max_steps") is not None:
                try:
                    ta_kwargs["max_steps"] = int(request.get("max_steps"))
                except (TypeError, ValueError):
                    pass
            training_args = TrainingArguments(**ta_kwargs)

            # Steps ≈ optimizer updates (batch × grad accumulation).
            import math

            from transformers import TrainerCallback

            from training_progress import (
                StepMetricsTracker,
                format_metrics_message,
                mean_tokens_per_sample,
            )

            steps_per_epoch = max(
                1, math.ceil(len(tokenized) / max(1, batch_size * gas))
            )
            total_steps = steps_per_epoch * max(1, int(num_epochs))
            if request.get("max_steps") is not None:
                try:
                    ms = int(request.get("max_steps"))
                    if ms > 0:
                        total_steps = min(total_steps, ms)
                except (TypeError, ValueError):
                    pass

            mean_tok = mean_tokens_per_sample(tokenized, fallback=float(max_length))
            samples_per_step = float(batch_size * gas)

            class MetricsProgressCallback(TrainerCallback):
                """T3: emit loss / tok/s / VRAM on Trainer log events."""

                def __init__(self) -> None:
                    self.tracker = StepMetricsTracker(
                        total_steps=total_steps,
                        samples_per_step=samples_per_step,
                        mean_tokens_per_sample=mean_tok,
                    )

                def on_log(self, args, state, control, logs=None, **kwargs):
                    logs = logs or {}
                    step = int(getattr(state, "global_step", 0) or 0)
                    if step <= 0:
                        return
                    loss = logs.get("loss")
                    lr = logs.get("learning_rate")
                    epoch = logs.get("epoch")
                    try:
                        loss_f = float(loss) if loss is not None else None
                    except (TypeError, ValueError):
                        loss_f = None
                    try:
                        lr_f = float(lr) if lr is not None else None
                    except (TypeError, ValueError):
                        lr_f = None
                    try:
                        epoch_f = float(epoch) if epoch is not None else None
                    except (TypeError, ValueError):
                        epoch_f = None
                    metrics = self.tracker.on_step(
                        step=step,
                        loss=loss_f,
                        learning_rate=lr_f,
                        epoch=epoch_f,
                        torch_mod=torch,
                    )
                    progress = 30.0
                    if self.tracker.total_steps > 0:
                        progress = 30.0 + (
                            metrics["step"] / self.tracker.total_steps
                        ) * 60.0
                        if progress > 90.0:
                            progress = 90.0
                    STATE.send_progress(
                        progress,
                        format_metrics_message(metrics),
                        metrics=metrics,
                    )

            data_collator, collate_mode = build_sft_collator(
                STATE.tokenizer,
                padding_free=padding_free,
                flash_attn_kwargs=flash_kw,
            )
            STATE.send_progress(
                28.0,
                f"Collator={collate_mode} (padding_free={str(padding_free).lower()})",
            )

            trainer = Trainer(
                model=STATE.model,
                args=training_args,
                train_dataset=tokenized,
                data_collator=data_collator,
                callbacks=[MetricsProgressCallback()],
            )

            # Train
            train_result = trainer.train()

            STATE.send_progress(90.0, "Saving model...")

            # Save the LoRA adapter
            adapter_path = os.path.join(output_dir, "lora_adapter")
            STATE.model.save_pretrained(adapter_path)
            STATE.tokenizer.save_pretrained(adapter_path)

            result = {
                "status": "ok",
                "output_dir": output_dir,
                "adapter_path": adapter_path,
                "train_loss": train_result.training_loss,
                "train_samples": len(training_data),
                "format": fmt_mode,
                "max_length": max_length,
                "packing": packing,
                "padding_free": padding_free,
                "padding_free_flash_attn": flash_kw,
                "attn_implementation": attn_impl or "default",
                "collate": collate_mode,
                # Applied whenever we can split prompt/response (not modelfile).
                "completion_only_loss": bool(
                    completion_only and fmt_mode != "modelfile"
                ),
                "gradient_checkpointing": grad_ckpt,
                "optim": optim_name,
                "gradient_accumulation_steps": gas,
            }

            # T7: optional register (ADAPTER Modelfile / create) + GGUF export
            if request.get("register_model") or request.get("export_gguf"):
                try:
                    from training_export import run_export

                    def _unload_for_export() -> None:
                        # Drop PEFT/base from GPU after merge so convert_hf_to_gguf
                        # does not compete with resident training weights.
                        STATE.unload_model(reason="export_unload")

                    export_info = run_export(
                        request=request,
                        model=STATE.model,
                        tokenizer=STATE.tokenizer,
                        model_name=model_name,
                        output_dir=output_dir,
                        adapter_path=adapter_path,
                        progress=STATE.send_progress,
                        unload_fn=_unload_for_export,
                    )
                    if export_info:
                        result["export"] = export_info
                except Exception as exp_err:
                    traceback.print_exc()
                    result["export"] = {"status": "error", "error": str(exp_err)}

            STATE.send_progress(100.0, "Training complete")
            return result

        except Exception as e:
            traceback.print_exc()
            if _is_cuda_oom(e):
                # Skip _prepare_vram_relief_wait/_wait_vram_relief_after_oom here:
                # we are not retrying this job, so there is nothing to unblock.
                # Go's ack will call Python's ack_vram_headroom(job_id), which
                # does a no-op pop (nothing was registered), so no lost-wakeup risk.
                # We still notify so Go frees inference VRAM for the *next* job.
                STATE._notify_cuda_oom(e, "train")
                _empty_device_cache()
            return {"status": "error", "error": str(e)}
    finally:
        STATE.training_active = False
        STATE.schedule_idle_unload()


def _write_video_artifact_sidecar(job: Job, output_path: str) -> None:
    """Durable {id}.json next to the mp4 so GET /v1/videos survives queue wipe / OOM restart."""
    try:
        out = Path(output_path)
        if not out.is_file() or out.stat().st_size < _min_artifact_bytes(str(out)):
            return
        ttl_raw = os.environ.get("ZEROLLAMA_VIDEO_ARTIFACT_TTL", "").strip()
        ttl_sec = 24 * 3600
        if ttl_raw:
            try:
                ttl_sec = int(ttl_raw)
            except ValueError:
                pass
        created = int(datetime.utcnow().timestamp())
        try:
            # Prefer Go-stamped submitted_at when present.
            if job.submitted_at:
                created = int(datetime.fromisoformat(job.submitted_at.replace("Z", "+00:00")).timestamp())
        except Exception:
            pass
        meta = {
            "id": job.id,
            "object": "video",
            "created_at": created,
            "status": "completed",
            "model": (job.data or {}).get("video_model") or "",
            "progress": 100,
            "size": (job.data or {}).get("video_size") or "",
            "output_path": str(out),
            "expires_at": created + max(60, ttl_sec),
        }
        side = out.with_suffix(".json")
        tmp = Path(str(side) + ".tmp")
        tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        tmp.replace(side)
        print(f"WORKER: wrote video artifact sidecar {side}", flush=True)
    except Exception as exc:
        print(f"WORKER: WARN video sidecar not written: {exc}", flush=True)


def _expand_run_script_job_id(data: Dict[str, Any], job_id: str) -> Dict[str, Any]:
    """Replace {job_id} in output_path and every string env value; set TRAINING_JOB_ID.

    Why all env keys, not only WAN_OUTPUT_PATH: Go submits before Python assigns the
    uuid. Music 3 (MUSIC3_OUTPUT_PATH), LTX, and future wrappers used the same token
    and silently wrote a literal '{job_id}.wav' while GET .../content looked for the
    expanded path.
    """
    out = dict(data)
    if op := out.get("output_path"):
        out["output_path"] = str(op).replace("{job_id}", job_id)
    env = out.get("env")
    if isinstance(env, dict):
        env = dict(env)
        for key, val in list(env.items()):
            if isinstance(val, str) and "{job_id}" in val:
                env[key] = val.replace("{job_id}", job_id)
        env.setdefault("TRAINING_JOB_ID", job_id)
        env.setdefault("JOB_ID", job_id)
        out["env"] = env
    return out


def _script_subprocess_env(python_bin: str, extra_env: Dict[str, Any]) -> Dict[str, str]:
    """Build env for run_script child processes.

    When python_bin is an external venv (Wan), do not inherit embed/training PYTHONPATH—
    otherwise the child loads torch from venv-training instead of the Wan venv.
    """
    env = os.environ.copy()
    env.update({k: str(v) for k, v in extra_env.items()})
    if python_bin != sys.executable:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        venv = str(extra_env.get("WAN_VENV", "")).strip()
        if venv:
            env["VIRTUAL_ENV"] = str(Path(venv).expanduser())
        wan_repo = str(extra_env.get("WAN_REPO", "")).strip()
        if wan_repo:
            # generate.py imports `wan` from the repo tree (cwd is also set, but be explicit).
            env["PYTHONPATH"] = str(Path(wan_repo).expanduser())
        # Darwin: embedded training torch is often on DYLD_LIBRARY_PATH; strip foreign
        # torch/lib dirs so Wan's interpreter loads its own libtorch.
        try:
            scripts = Path(__file__).resolve().parent / "scripts" / "video"
            if str(scripts) not in sys.path:
                sys.path.insert(0, str(scripts))
            from wan_torch_compat import sanitize_ld_library_path_for_pytorch

            sanitize_ld_library_path_for_pytorch(env, python=python_bin)
        except Exception:
            pass
    # Containment: leave CPU for zerollama serve; Go passes WAN_OMP_NUM_THREADS.
    omp = str(env.get("WAN_OMP_NUM_THREADS") or env.get("OMP_NUM_THREADS") or "2").strip() or "2"
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env.setdefault(k, omp)
    return env


def _run_script_preexec(extra_env: Dict[str, Any]):
    """Return Popen preexec_fn that applies WAN_RLIMIT_AS_GIB (address-space cap).

    WHY: without a cap the Wan child can grow until the kernel OOM-kills serve.
    Prefer failing the job (SIGSEGV/ENOMEM in child) over taking down the coordinator.
    """
    raw = str(extra_env.get("WAN_RLIMIT_AS_GIB", "")).strip()
    if not raw or raw in ("0", "off", "Off", "OFF"):
        return None
    try:
        gib = int(raw)
    except ValueError:
        return None
    if gib <= 0:
        return None
    limit = gib * (1024**3)

    def _preexec():
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
            print(f"WORKER: applied RLIMIT_AS={gib}GiB to run_script child", flush=True)
        except Exception as e:
            print(f"WORKER: WARN RLIMIT_AS not applied: {e}", flush=True)

    return _preexec


def _kill_run_script_tree(process: "subprocess.Popen[Any]") -> None:
    """SIGKILL the run_script session (wrapper + torchrun ranks), not only the launcher PID.

    WHY: Wan-Dancer / Animate-2 launch torchrun children; killing only the wrapper leaves
    eight GPU workers holding the exclusive lease's devices after timeout/teardown.
    Requires start_new_session=True on Popen so process.pid is the session leader.
    """
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError, AttributeError):
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except Exception:
        pass

def _resolve_script_python(request: Dict[str, Any], extra_env: Dict[str, Any]) -> str:
    """Pick the interpreter for run_script jobs (Wan venv when configured).

    Why not sys.executable: embed CPython loads this module for control plane only; Wan needs
    the venv from install_wan_video.sh (python_bin from Go or WAN_PYTHON/WAN_VENV in env).
    """
    if pb := request.get("python_bin"):
        pb = str(pb).strip()
        if pb:
            return pb
    if pb := str(extra_env.get("WAN_PYTHON", "")).strip():
        return pb
    if venv := str(extra_env.get("WAN_VENV", "")).strip():
        candidate = Path(venv).expanduser() / "bin" / "python3"
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def run_local_script(request: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a local training script and monitor its progress.
    
    This allows the worker to control external training scripts (like the
    dynamically generated train_script.py from huggingface_backend.rs) while
    keeping the GPU/PyTorch environment persistent.
    
    Args:
        request: Dict containing:
            - script_path: Path to the Python script to execute
            - script_args: Optional list of command line arguments
            - working_dir: Optional working directory
            - env: Optional dict of environment variables to add
            - timeout: Optional timeout in seconds (default: 3600)
    
    Returns:
        Dict with status, output, and any parsed progress info
    """
    try:
        script_path = request.get("script_path")
        if not script_path:
            return {"status": "error", "error": "script_path is required"}
            
        script_path = Path(script_path)
        if not script_path.exists():
            return {"status": "error", "error": f"Script not found: {script_path}"}
            
        script_args = request.get("script_args", [])
        working_dir = request.get("working_dir")
        extra_env = request.get("env", {})
        timeout_secs = request.get("timeout", 3600)  # 1 hour default
        
        STATE.send_progress(0.0, f"Starting script: {script_path.name}")
        
        python_bin = _resolve_script_python(request, extra_env)
        env = _script_subprocess_env(python_bin, extra_env)

        # Build command
        cmd = [python_bin, str(script_path)] + list(script_args)
        
        print(f"WORKER: Executing script: {' '.join(cmd)}", flush=True)
        if working_dir:
            print(f"WORKER: Working directory: {working_dir}", flush=True)
        
        # Merge stderr into stdout so wrapper diagnostics (eprint) and child output
        # are captured in one stream (matches wan_video_generate.py for generate.py).
        # start_new_session: timeout/teardown can killpg torchrun + ranks with the wrapper.
        preexec = _run_script_preexec(extra_env)
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=working_dir,
            env=env,
            text=True,
            bufsize=1,  # Line buffered
            preexec_fn=preexec,
            start_new_session=True,
        )

        stdout_lines: List[str] = []
        stdout_keep = 200  # ring buffer — Wan2GP tqdm+PROGRESS can be millions of lines
        last_progress = 0.0
        training_complete = False
        early_completed = False
        last_script_log = 0.0
        last_logged_progress = -1.0
        # After TRAINING_COMPLETE + artifact on disk, kill the child if it does not
        # exit quickly. Wan2GP/mmgp/torch atexit can re-hook and spike RSS until the
        # kernel OOM-kills the whole zerollama cgroup — after a successful mp4.
        teardown_grace_sec = float(os.environ.get("ZEROLLAMA_RUN_SCRIPT_TEARDOWN_GRACE_SEC", "2") or "2")

        # Monitor stdout for progress updates
        # Format expected: "PROGRESS:XX:message" where XX is 0-100
        progress_pattern = re.compile(r"PROGRESS:(\d+(?:\.\d+)?):?(.*)")
        # tqdm / mmgp reload spam — keep journal + embed heap usable
        tqdm_noise = re.compile(
            r"(\|\s*\d+%\|)|(\dit/s)|(\d+%\s*\|)|(Hooked to model)|(Async loading plan)|"
            r"(Loading Model ')|(Encoding Text Prompt)|(VAE Decoding:)|(Padded dimensions)"
        )

        def _artifact_ready() -> Optional[str]:
            return run_script_artifact_ready(request.get("output_path"))

        def _keep_stdout(line: str) -> None:
            stdout_lines.append(line)
            if len(stdout_lines) > stdout_keep:
                del stdout_lines[: len(stdout_lines) - stdout_keep]

        def _should_print_script(line: str, is_progress: bool, progress_val: float) -> bool:
            """Rate-limit SCRIPT journal lines.

            WHY: astra 2026-10-02 — journald suppressed ~11M lines from one LTX job;
            embed also kept every line in stdout_lines → ~10–34 GiB RSS in zerollama
            and OOM after a good mp4.
            """
            nonlocal last_script_log, last_logged_progress
            lower = line.lower()
            if "training_complete" in lower or "traceback" in lower or lower.startswith("error"):
                return True
            if is_progress:
                if progress_val + 0.05 < last_logged_progress:
                    return False
                if progress_val - last_logged_progress < 1.0 and progress_val < 99.5:
                    return False
                last_logged_progress = progress_val
                return True
            if tqdm_noise.search(line):
                now = time.time()
                if now - last_script_log < 5.0:
                    return False
                last_script_log = now
                return True
            now = time.time()
            if now - last_script_log < 0.5:
                return False
            last_script_log = now
            return True

        def _early_complete_from_artifact() -> None:
            """Flip job → completed as soon as TRAINING_COMPLETE + mp4 exist.

            WHY before process.wait: OpenAI GET /v1/videos and /content must succeed
            while the child is still in destructor hell (or about to be SIGKILL'd).
            Embedded job_status takes the GIL; a multi-minute teardown flood blocked
            polls for ~2 min then OOM'd serve before clients ever saw completed.
            """
            nonlocal early_completed
            if early_completed or not training_complete:
                return
            output_path = _artifact_ready()
            if not output_path:
                return
            early_completed = True
            jid = STATE.current_job_id
            early_result = {
                "status": "ok",
                "return_code": 0,
                "training_complete": True,
                "early_complete": True,
                "final_progress": max(last_progress, 100.0),
                "output_path": output_path,
            }
            if jid:
                JOB_QUEUE.complete_job(jid, early_result)
                job = JOB_QUEUE.get_job(jid)
                if job is not None:
                    STATE.broadcast_to_job_owner(
                        job,
                        {
                            "type": "job_completed",
                            "job_id": jid,
                            "result": early_result,
                        },
                    )
                    _write_video_artifact_sidecar(job, output_path)
            STATE.send_progress(100.0, "artifact ready (early complete)")
            print(
                f"WORKER: early-complete run_script job={jid} output={output_path} "
                f"(teardown grace {teardown_grace_sec}s then SIGKILL if still alive)",
                flush=True,
            )

            def _kill_teardown():
                if process.poll() is not None:
                    return
                print(
                    "WORKER: SIGKILL run_script process group after TRAINING_COMPLETE "
                    "(skip mmgp/torch teardown OOM; reclaim torchrun ranks)",
                    flush=True,
                )
                _kill_run_script_tree(process)

            if teardown_grace_sec <= 0:
                _kill_teardown()
            else:
                t = threading.Timer(teardown_grace_sec, _kill_teardown)
                t.daemon = True
                t.start()

        def read_output():
            nonlocal last_progress, training_complete
            assert process.stdout is not None
            while True:
                line = process.stdout.readline()
                if not line:
                    break

                line = line.rstrip()
                _keep_stdout(line)
                lower = line.lower()
                match = progress_pattern.match(line)
                is_progress = match is not None
                progress_val = float(match.group(1)) if match else 0.0

                if "traceback" in lower or (lower.startswith("error") and not is_progress):
                    print(f"SCRIPT ERROR: {line}", flush=True)
                elif "error" in lower or "warning" in lower:
                    if _should_print_script(line, False, 0.0):
                        print(f"SCRIPT ERROR: {line}", flush=True)
                elif _should_print_script(line, is_progress, progress_val):
                    print(f"SCRIPT: {line}", flush=True)

                if match:
                    progress = progress_val
                    message = match.group(2).strip() if match.group(2) else ""
                    # WHY monotonic: Wan2GP/mmgp load phases emit oscillating sub-step %;
                    # never move the OpenAI job progress bar backwards.
                    if progress + 0.01 < last_progress:
                        continue
                    last_progress = progress
                    STATE.send_progress(progress, message)

                if "TRAINING_COMPLETE" in line:
                    training_complete = True
                    _early_complete_from_artifact()

        stdout_thread = threading.Thread(target=read_output, daemon=True)
        stdout_thread.start()

        # Wait for process with timeout
        try:
            return_code = process.wait(timeout=timeout_secs)
        except subprocess.TimeoutExpired:
            print(
                f"WORKER: run_script timed out after {timeout_secs}s; "
                "killing process group (wrapper + torchrun ranks)",
                flush=True,
            )
            _kill_run_script_tree(process)
            return {
                "status": "error",
                "error": f"Script timed out after {timeout_secs} seconds",
                "stdout": "\n".join(stdout_lines[-100:]),
            }

        # Process exited; stdout is at EOF so the reader thread should finish quickly.
        stdout_thread.join(timeout=10)
        if stdout_thread.is_alive():
            print("WORKER: script stdout reader still running after process exit", flush=True)

        requested = request.get("output_path")
        output_path = _artifact_ready()
        if requested and os.path.exists(requested) and not output_path:
            return {
                "status": "error",
                "error": f"output at {requested} is empty, too small, or not a file",
                "return_code": return_code,
                "stdout": "\n".join(stdout_lines[-100:]),
            }

        # Success if clean exit, or early-complete + artifact (SIGKILL/-9 is expected).
        if return_code != 0:
            if early_completed or (training_complete and output_path):
                print(
                    f"WORKER: run_script exit={return_code} after TRAINING_COMPLETE; "
                    f"treating as success (artifact={output_path})",
                    flush=True,
                )
            else:
                stdout = "\n".join(stdout_lines).strip()
                err = f"Script exited with code {return_code}"
                if stdout:
                    # Last lines are the traceback or the wrapper's own message.
                    # The HTTP status used to keep only the exit code.
                    tail = stdout[-600:]
                    err = f"{err}: {tail}"
                return {
                    "status": "error",
                    "error": err,
                    "return_code": return_code,
                    "stdout": stdout,
                }

        STATE.send_progress(100.0, "Script completed successfully")

        result = {
            "status": "ok",
            "return_code": 0 if return_code == 0 else return_code,
            "training_complete": training_complete,
            "early_complete": early_completed,
            "final_progress": last_progress,
            # Cap retained stdout — full Wan2GP logs are multi-GB and live in JOB_QUEUE.
            "stdout": "\n".join(stdout_lines),
        }
        if output_path:
            result["output_path"] = output_path
        return result
        
    except Exception as e:
        traceback.print_exc()
        return {"status": "error", "error": str(e)}


def handle_request(request: Dict[str, Any], client_id: Optional[str] = None) -> Dict[str, Any]:
    """Handle incoming request"""
    cmd = request.get("cmd", "")
    
    if cmd == "ping":
        queue_status = JOB_QUEUE.get_queue_status()
        cuda_ok = bool(torch is not None and torch.cuda.is_available())
        return {
            "status": "ok",
            "message": "pong",
            "device": STATE.device,
            "model_loaded": STATE.current_model_name,
            "cuda_available": cuda_ok,
            "mps_available": _mps_available(),
            "training_stack": _TRAINING_STACK_READY,
            "queue": queue_status,
        }
    
    # ========================================================================
    # Job Queue Commands
    # ========================================================================
    
    elif cmd == "submit_job":
        # Queue a training job (non-blocking)
        job_cmd = request.get("job_cmd", "train")  # train | run_script | grpo
        if job_cmd in ("", "sft"):
            job_cmd = "train"
        elif job_cmd == "rl":
            job_cmd = "grpo"
        if job_cmd not in ("train", "run_script", "grpo"):
            return {
                "status": "error",
                "error": f"unknown job_cmd {job_cmd!r} (want train|run_script|grpo|rl)",
            }
        data = request.get("data", {})
        job_id = JOB_QUEUE.submit(job_cmd, data, client_id)
        return {
            "status": "ok",
            "job_id": job_id,
            "message": f"Job {job_id} queued",
            "queue": JOB_QUEUE.get_queue_status(),
        }
    
    elif cmd == "job_status":
        # Get status of a specific job
        job_id = request.get("job_id")
        if not job_id:
            return {"status": "error", "error": "job_id required"}
        job = JOB_QUEUE.get_job(job_id)
        if not job:
            return {"status": "error", "error": f"Job {job_id} not found"}
        return {
            "status": "ok",
            "job": job.to_dict(),
        }
    
    elif cmd == "list_jobs":
        # List all jobs
        limit = request.get("limit", 50)
        jobs = JOB_QUEUE.list_jobs(limit)
        return {
            "status": "ok",
            "jobs": jobs,
            "queue": JOB_QUEUE.get_queue_status(),
        }
    
    elif cmd == "cancel_job":
        # Cancel a pending job
        job_id = request.get("job_id")
        if not job_id:
            return {"status": "error", "error": "job_id required"}
        if JOB_QUEUE.cancel_job(job_id):
            return {"status": "ok", "message": f"Job {job_id} cancelled"}
        else:
            return {"status": "error", "error": f"Cannot cancel job {job_id} (may be running or completed)"}
    
    elif cmd == "queue_status":
        # Get queue statistics
        return {
            "status": "ok",
            "queue": JOB_QUEUE.get_queue_status(),
        }
    
    # ========================================================================
    # Synchronous Commands (backward compatibility - blocks until complete)
    # ========================================================================
        
    elif cmd == "train":
        # Synchronous training (blocks until complete)
        return process_training_request(request.get("data", {}))
        
    elif cmd == "run_script":
        # Synchronous script execution (blocks until complete)
        return run_local_script(request.get("data", {}))
        
    elif cmd == "unload":
        # Unload model to free memory (also cancels idle-unload timer)
        unloaded = STATE.unload_model(reason="manual")
        return {
            "status": "ok",
            "message": "Model unloaded" if unloaded else "No model loaded",
        }
        
    elif cmd == "shutdown":
        STATE.running = False
        return {"status": "ok", "message": "Shutting down"}
        
    else:
        return {"status": "error", "error": f"Unknown command: {cmd}"}


def handle_client(conn: socket.socket, addr, client_id: str):
    """Handle a single client connection in its own thread"""
    print(f"WORKER: Client {client_id} connected from {addr}", flush=True)
    STATE.register_client(client_id, conn)
    
    buffer = b""
    try:
        while STATE.running:
            try:
                conn.settimeout(1.0)
                data = conn.recv(4096)
                if not data:
                    break
                buffer += data
                
                # Check for complete messages
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    if line:
                        try:
                            request = json.loads(line.decode())
                            response = handle_request(request, client_id)
                            response["type"] = "result"
                            conn.sendall((json.dumps(response) + "\n").encode())
                        except json.JSONDecodeError as e:
                            error_response = {"type": "result", "status": "error", "error": f"Invalid JSON: {e}"}
                            conn.sendall((json.dumps(error_response) + "\n").encode())
                            
            except socket.timeout:
                continue
            except Exception as e:
                print(f"WORKER: Error handling client {client_id}: {e}", flush=True)
                break
    finally:
        STATE.unregister_client(client_id)
        try:
            conn.close()
        except:
            pass
        print(f"WORKER: Client {client_id} disconnected", flush=True)


def run_server(address: str):
    """Run the worker server
    
    Args:
        address: Either a Unix socket path (e.g., /tmp/worker.sock) 
                 or TCP address (e.g., 0.0.0.0:9500 or tcp:0.0.0.0:9500)
    """
    STATE.socket_path = address
    
    # Determine socket type
    use_tcp = address.startswith("tcp:") or ":" in address and not address.startswith("/")
    
    if use_tcp:
        # TCP socket
        addr = address.replace("tcp:", "")
        if ":" in addr:
            host, port = addr.rsplit(":", 1)
            port = int(port)
        else:
            host = "0.0.0.0"
            port = int(addr)
        
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(10)  # Allow more pending connections
        server.settimeout(1.0)
        
        print(f"WORKER: Training worker listening on TCP {host}:{port}", flush=True)
    else:
        # Unix socket
        if os.path.exists(address):
            os.unlink(address)
            
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(address)
        server.listen(10)  # Allow more pending connections
        server.settimeout(1.0)
        
        print(f"WORKER: Training worker listening on Unix socket {address}", flush=True)
    
    cuda_ok = bool(torch is not None and torch.cuda.is_available())
    print(
        f"WORKER: Device: {STATE.device}, CUDA available: {cuda_ok}, "
        f"MPS available: {_mps_available()}, training_stack={_TRAINING_STACK_READY}",
        flush=True,
    )
    if cuda_ok:
        print(f"WORKER: GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"WORKER: GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB", flush=True)
    elif _mps_available():
        print("WORKER: Using Apple Metal (MPS) for training", flush=True)
    elif not _TRAINING_STACK_READY:
        print(
            "WORKER: training stack deferred (torch not loaded); run_script video jobs OK",
            flush=True,
        )
    if IDLE_UNLOAD_SEC > 0:
        print(
            f"WORKER: Idle GPU unload enabled: TRAINING_WORKER_IDLE_UNLOAD_SEC={IDLE_UNLOAD_SEC}",
            flush=True,
        )
    else:
        print(
            "WORKER: Idle GPU unload disabled (TRAINING_WORKER_IDLE_UNLOAD_SEC is 0 or negative)",
            flush=True,
        )
    
    # Start job processor thread
    processor_thread = threading.Thread(target=job_processor, daemon=True)
    processor_thread.start()
    print("WORKER: Job queue enabled - multiple clients can submit jobs", flush=True)
    
    # Signal handler for graceful shutdown
    def signal_handler(sig, frame):
        print("WORKER: Received shutdown signal", flush=True)
        STATE.running = False
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    client_threads: List[threading.Thread] = []
    client_counter = 0
    
    while STATE.running:
        try:
            conn, addr = server.accept()
            client_counter += 1
            client_id = f"client_{client_counter}"
            
            # Handle client in separate thread
            thread = threading.Thread(
                target=handle_client,
                args=(conn, addr, client_id),
                daemon=True
            )
            thread.start()
            client_threads.append(thread)
            
            # Cleanup finished threads periodically
            client_threads = [t for t in client_threads if t.is_alive()]
            
        except socket.timeout:
            continue
        except Exception as e:
            if STATE.running:
                print(f"WORKER: Server error: {e}", flush=True)
    
    # Wait for threads to finish
    print("WORKER: Waiting for client threads to finish...", flush=True)
    for thread in client_threads:
        thread.join(timeout=5.0)
                
    # Cleanup
    server.close()
    # Only unlink if it's a Unix socket path (not TCP)
    if not use_tcp and os.path.exists(address):
        os.unlink(address)
    print("WORKER: Shutdown complete", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: training_worker.py <address>")
        print("  Unix socket: training_worker.py /tmp/worker.sock")
        print("  TCP socket:  training_worker.py 0.0.0.0:9500")
        print("  TCP socket:  training_worker.py tcp:0.0.0.0:9500")
        sys.exit(1)
        
    address = sys.argv[1]
    run_server(address)
