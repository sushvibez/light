package cli

import "testing"

// The templates in examples/batch parse: three rows each, the prompt from
// its columns, the settings read.
func TestBatchExamples(t *testing.T) {
	img, parts, err := readBatchCSV("../examples/batch/image.csv", ", ")
	if err != nil || len(img) != 3 || len(parts) != 3 || img[0].seed == nil || *img[0].seed != 7 || img[1].out != "fisherman.png" || *img[2].width != 1216 {
		t.Fatalf("image.csv: %d rows, %v, %v", len(img), parts, err)
	}
	vid, err := readH3Batch("../examples/batch/video.csv", ", ", 345, 0)
	if err != nil || len(vid) != 3 || vid[0].frames != 124 || vid[1].frames != 243 || vid[1].out != "fisherman.mp4" || !vid[0].seedSet {
		t.Fatalf("video.csv: %d rows, %v", len(vid), err)
	}
	t.Log(img[0].prompt)
	t.Log(vid[0].prompt)
}
