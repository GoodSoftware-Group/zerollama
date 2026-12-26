//go:build !darwin

package ollamarunner

func platformThermalState() int {
	return thermalNominal
}
