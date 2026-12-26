//go:build darwin

package ollamarunner

/*
#cgo CFLAGS: -x objective-c
#cgo LDFLAGS: -framework Foundation
#import <Foundation/Foundation.h>

// zerollama_thermal_state returns NSProcessInfo.thermalState:
// 0=nominal, 1=fair, 2=serious, 3=critical.
int zerollama_thermal_state(void) {
	return (int)[[NSProcessInfo processInfo] thermalState];
}
*/
import "C"


func platformThermalState() int {
	return int(C.zerollama_thermal_state())
}
