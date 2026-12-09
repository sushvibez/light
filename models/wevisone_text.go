package models

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// WeVisOne-VL's prompt templates and reply parsing (wevisone_vl/prompts.py,
// engine.parse_seg_boxes and visualization.parse_predictions).

// WeVisOneTasks are the task names WeVisOnePrompt takes.
var WeVisOneTasks = []string{"detection", "referring", "point", "count_box", "count_point",
	"segmentation", "matting", "ocr", "ocr_grounding", "visual_prompt", "freeform"}

// WeVisOnePrompt builds the instruction the checkpoint was trained on.
// Detection and point labels are query's non-empty lines; a referring
// expression is the whole query. refBoxes are pixel x1, y1, x2, y2 boxes in
// an image of width x height (visual_prompt only).
func WeVisOnePrompt(task, query string, refBoxes [][4]float64, width, height int) (string, error) {
	task = strings.ToLower(strings.TrimSpace(task))
	var labels []string
	for _, l := range strings.Split(query, "\n") {
		if l = strings.TrimSpace(l); l != "" {
			labels = append(labels, l)
		}
	}
	text := strings.TrimSpace(query)
	phrase := text
	if text != "" && !strings.ContainsAny(text[len(text)-1:], ".?!") {
		phrase += "."
	}
	orObjects := text
	if orObjects == "" {
		orObjects = "objects"
	}
	switch task {
	case "detection":
		return "Locate all the instances that match the following description: " + strings.Join(labels, ". ") + ".", nil
	case "referring":
		return "Locate the instances that match the following description: " + phrase, nil
	case "point":
		return "point to: " + strings.Join(labels, ". "), nil
	case "count_box":
		return "How many " + orObjects + " in the image? Please count them with boxes.", nil
	case "count_point":
		return "How many " + orObjects + " in the image?", nil
	case "segmentation", "matting":
		return "Locate the instances that match the following description and provide the alpha mattes: " + phrase, nil
	case "ocr":
		return "detect all the word in the box format", nil
	case "ocr_grounding":
		return "Locate the following text in the image: " + text, nil
	case "visual_prompt":
		var enc []string
		for _, b := range refBoxes {
			if width <= 0 || height <= 0 {
				continue
			}
			vals := [4]float64{b[0] / float64(width), b[1] / float64(height), b[2] / float64(width), b[3] / float64(height)}
			var s strings.Builder
			for _, v := range vals {
				fmt.Fprintf(&s, "<%d>", max(0, min(1000, int(v*1000))))
			}
			enc = append(enc, s.String())
		}
		return "Locate all similar objects in the image based on the reference boxes: <ref>object 1</ref><box>" +
			strings.Join(enc, ",") + "</box>", nil
	case "freeform":
		return text, nil
	}
	return "", fmt.Errorf("unknown task %q; choose from %s", task, strings.Join(WeVisOneTasks, ", "))
}

var (
	wvBoxRE   = regexp.MustCompile(`(?is)<box>(.*?)(?:</box>|$)`)
	wvCoordRE = regexp.MustCompile(`<(\d{1,4})>`)
	wvSegRE   = regexp.MustCompile(`(?i)<OBJ>`)
	wvRefRE   = regexp.MustCompile(`(?is)<ref>(.*?)</ref>\s*<(box|point|polygon)>(.*?)(?:</(?:box|point|polygon)>|<ref>|$)`)
)

func wvCoords(s string) []int {
	var out []int
	for _, m := range wvCoordRE.FindAllStringSubmatch(s, -1) {
		v, _ := strconv.Atoi(m[1])
		out = append(out, v)
	}
	return out
}

// ParseWeVisOneSegBoxes returns the normalised x1, y1, x2, y2 boxes each
// followed by <OBJ> in a reply, in order (engine.parse_seg_boxes): the
// decoder's box for each <OBJ> state.
func ParseWeVisOneSegBoxes(text string) [][4]float64 {
	text, _, _ = strings.Cut(text, "<|im_end|>")
	var boxes [][4]float64
	for _, m := range wvBoxRE.FindAllStringSubmatch(text, -1) {
		parts := wvSegRE.Split(m[1], -1)
		for _, prefix := range parts[:len(parts)-1] {
			n := wvCoords(prefix)
			if len(n) < 4 {
				continue
			}
			x1, y1, x2, y2 := n[len(n)-4], n[len(n)-3], n[len(n)-2], n[len(n)-1]
			if x1 >= 0 && y1 >= 0 && x2 <= 1000 && y2 <= 1000 && x1 <= 1000 && y1 <= 1000 && x2 > x1 && y2 > y1 {
				boxes = append(boxes, [4]float64{float64(x1) / 1000, float64(y1) / 1000, float64(x2) / 1000, float64(y2) / 1000})
			}
		}
	}
	return boxes
}

// WeVisOneShape is one parsed box ([x1, y1, x2, y2]) or point ([x, y]) in
// pixels.
type WeVisOneShape struct {
	Type   string    `json:"type"`
	Coords []float64 `json:"coords"`
}

// WeVisOneLabel groups the shapes of one <ref> label.
type WeVisOneLabel struct {
	Label  string          `json:"label"`
	Shapes []WeVisOneShape `json:"shapes"`
}

// ParseWeVisOnePredictions parses a reply's <ref>label</ref><box|point>...
// groups into pixel coordinates for an image of width x height
// (visualization.parse_predictions): labels in first-seen order, boxes
// with x2 <= x1 or y2 <= y1 dropped, labels left without shapes removed.
func ParseWeVisOnePredictions(text string, width, height int) []WeVisOneLabel {
	text, _, _ = strings.Cut(text, "<|im_end|>")
	text, _, _ = strings.Cut(text, "<|endoftext|>")
	var out []WeVisOneLabel
	idx := map[string]int{}
	W, H := float64(width), float64(height)
	for _, m := range wvRefRE.FindAllStringSubmatch(text, -1) {
		label := strings.TrimSpace(m[1])
		if label == "" {
			label = "object"
		}
		i, ok := idx[label]
		if !ok {
			i = len(out)
			idx[label] = i
			out = append(out, WeVisOneLabel{Label: label})
		}
		shape := strings.ToLower(m[2])
		size := 4
		if shape == "point" {
			size = 2
		}
		for _, seg := range strings.Split(m[3], ",") {
			v := wvCoords(seg)
			for off := 0; off+size <= len(v); off += size {
				c := v[off : off+size]
				var coords []float64
				if size == 2 {
					coords = []float64{float64(c[0]) / 1000 * W, float64(c[1]) / 1000 * H}
				} else {
					coords = []float64{float64(c[0]) / 1000 * W, float64(c[1]) / 1000 * H, float64(c[2]) / 1000 * W, float64(c[3]) / 1000 * H}
					if coords[2] <= coords[0] || coords[3] <= coords[1] {
						continue
					}
				}
				out[i].Shapes = append(out[i].Shapes, WeVisOneShape{Type: shape, Coords: coords})
			}
		}
		if len(out[i].Shapes) == 0 {
			// predictions.pop(label): a later group with this label starts over at the end.
			out = append(out[:i], out[i+1:]...)
			delete(idx, label)
			for k, j := range idx {
				if j > i {
					idx[k] = j - 1
				}
			}
		}
	}
	return out
}
