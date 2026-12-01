package audio

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// WriteWAV16Channels writes interleaved 16-bit PCM with one channel per
// slice (all the same length), e.g. stereo [left, right].
func WriteWAV16Channels(w io.Writer, channels [][]float32, rate int) error {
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
	n := ns * nc * 2
	hdr := make([]byte, 44)
	copy(hdr[0:], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:], uint32(36+n))
	copy(hdr[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(hdr[16:], 16)
	binary.LittleEndian.PutUint16(hdr[20:], 1)
	binary.LittleEndian.PutUint16(hdr[22:], uint16(nc))
	binary.LittleEndian.PutUint32(hdr[24:], uint32(rate))
	binary.LittleEndian.PutUint32(hdr[28:], uint32(rate*nc*2))
	binary.LittleEndian.PutUint16(hdr[32:], uint16(nc*2))
	binary.LittleEndian.PutUint16(hdr[34:], 16)
	copy(hdr[36:], "data")
	binary.LittleEndian.PutUint32(hdr[40:], uint32(n))
	if _, err := w.Write(hdr); err != nil {
		return err
	}
	buf := make([]byte, n)
	for i := range ns {
		for c, ch := range channels {
			v := math.Round(float64(max(-1, min(1, ch[i]))) * 32767)
			binary.LittleEndian.PutUint16(buf[2*(i*nc+c):], uint16(int16(v)))
		}
	}
	_, err := w.Write(buf)
	return err
}
