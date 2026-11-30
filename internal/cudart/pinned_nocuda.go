//go:build nocuda || !cgo

package cudart

func MallocHostBytes(int) ([]byte, error) { return nil, errNoCUDA }
func FreeHostBytes([]byte) error          { return errNoCUDA }
func EventCreate() (uintptr, error)       { return 0, errNoCUDA }
func EventRecord(uintptr, uintptr) error  { return errNoCUDA }
func EventSynchronize(uintptr) error      { return errNoCUDA }
func EventDestroy(uintptr) error          { return errNoCUDA }
