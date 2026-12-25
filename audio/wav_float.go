package audio

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// WriteWAVFloatChannels writes interleaved 32-bit float WAV (format 3,
// soundfile's subtype "FLOAT") with one channel per slice, all the same
// length. Samples are written as they are, without clipping.
func WriteWAVFloatChannels(w io.Writer, channels [][]float32, rate int) error {
	nc := len(channels)
	if nc == 0 {
		return fmt.Errorf("audio: no channels")
	}
	ns := len(channels[0])
	for _, c := range channels {
		if len(c) != ns {
			return fmt.Errorf("audio: channels of %d and %d samples", ns, len(c))
		}
	}
	n := ns * nc * 4
	hdr := make([]byte, 44)
	copy(hdr[0:], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:], uint32(36+n))
	copy(hdr[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(hdr[16:], 16)
	binary.LittleEndian.PutUint16(hdr[20:], 3)
	binary.LittleEndian.PutUint16(hdr[22:], uint16(nc))
	binary.LittleEndian.PutUint32(hdr[24:], uint32(rate))
	binary.LittleEndian.PutUint32(hdr[28:], uint32(rate*nc*4))
	binary.LittleEndian.PutUint16(hdr[32:], uint16(nc*4))
	binary.LittleEndian.PutUint16(hdr[34:], 32)
	copy(hdr[36:], "data")
	binary.LittleEndian.PutUint32(hdr[40:], uint32(n))
	if _, err := w.Write(hdr); err != nil {
		return err
	}
	buf := make([]byte, n)
	for i := range ns {
		for c, ch := range channels {
			binary.LittleEndian.PutUint32(buf[4*(i*nc+c):], math.Float32bits(ch[i]))
		}
	}
	_, err := w.Write(buf)
	return err
}
