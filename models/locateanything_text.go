package models

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// LocateAnythingTasks are the task names LocateAnythingQuestion takes (the
// release worker's methods: detect, ground_single, ground_multi, point,
// detect_text, ground_text, ground_gui).
var LocateAnythingTasks = []string{"detection", "referring", "grounding", "point", "ocr", "ocr_grounding", "gui"}

// LocateAnythingQuestion is the worker's prompt for a task. Detection
// labels are query's comma- or newline-separated items, joined by </c>.
func LocateAnythingQuestion(task, query string) (string, error) {
	task = strings.ToLower(strings.TrimSpace(task))
	query = strings.TrimSpace(query)
	need := func() error {
		if query == "" {
			return fmt.Errorf("locateanything: task %s needs a query", task)
		}
		return nil
	}
	switch task {
	case "detection", "detect":
		var labels []string
		for _, l := range strings.FieldsFunc(query, func(r rune) bool { return r == ',' || r == '\n' }) {
			if l = strings.TrimSpace(l); l != "" {
				labels = append(labels, l)
			}
		}
		if len(labels) == 0 {
			return "", need()
		}
		return "Locate all the instances that matches the following description: " + strings.Join(labels, "</c>") + ".", nil
	case "referring", "ground_single":
		return "Locate a single instance that matches the following description: " + query + ".", need()
	case "grounding", "ground_multi":
		return "Locate all the instances that match the following description: " + query + ".", need()
	case "point", "pointing":
		return "Point to: " + query + ".", need()
	case "ocr", "detect_text":
		return "Detect all the text in box format.", nil
	case "ocr_grounding", "ground_text":
		return "Please locate the text referred as " + query + ".", need()
	case "gui", "ground_gui":
		return "Locate the region that matches the following description: " + query + ".", need()
	}
	return "", fmt.Errorf("locateanything: unknown task %q; choose from %s", task, strings.Join(LocateAnythingTasks, ", "))
}

// LocateAnythingPrompt is the processor's text for one image of
// imageTokens merged patches and a question (py_apply_chat_template, then
// <image-1> replaced by <image 1><img><IMG_CONTEXT>...</img>).
func LocateAnythingPrompt(question string, imageTokens int) string {
	return "<|im_start|>system\nYou are a helpful assistant.\n<|im_end|>\n<|im_start|>user\n<image 1><img>" +
		strings.Repeat("<IMG_CONTEXT>", imageTokens) + "</img>" + question + "<|im_end|>\n<|im_start|>assistant\n"
}

// LocateAnythingShape is one parsed box ([x1, y1, x2, y2]) or point
// ([x, y]) in pixels.
type LocateAnythingShape struct {
	Type   string    `json:"type"`
	Coords []float64 `json:"coords"`
}

// LocateAnythingLabel groups the shapes after one <ref> label ("" for
// shapes before any label).
type LocateAnythingLabel struct {
	Label  string                `json:"label"`
	Shapes []LocateAnythingShape `json:"shapes"`
}

var (
	laItemRE  = regexp.MustCompile(`(?s)<ref>(.*?)</ref>|<box>(.*?)</box>`)
	laCoordRE = regexp.MustCompile(`<(\d{1,4})>`)
)

// ParseLocateAnything reads a reply's <ref>label</ref> and
// <box><x1><y1><x2><y2></box> / <box><x><y></box> items (coordinates in
// [0, 1000]) into pixel shapes for an image of width x height, labels in
// first-seen order; <box>none</box> and labels without shapes are dropped.
func ParseLocateAnything(reply string, width, height int) []LocateAnythingLabel {
	reply, _, _ = strings.Cut(reply, "<|im_end|>")
	var out []LocateAnythingLabel
	at := map[string]int{}
	label := ""
	for _, m := range laItemRE.FindAllStringSubmatch(reply, -1) {
		if strings.HasPrefix(m[0], "<ref>") {
			label = strings.TrimSpace(m[1])
			continue
		}
		var c []float64
		for _, g := range laCoordRE.FindAllStringSubmatch(m[2], -1) {
			v, _ := strconv.Atoi(g[1])
			c = append(c, float64(v)/1000)
		}
		var s LocateAnythingShape
		switch len(c) {
		case 4:
			s = LocateAnythingShape{Type: "box", Coords: []float64{c[0] * float64(width), c[1] * float64(height), c[2] * float64(width), c[3] * float64(height)}}
		case 2:
			s = LocateAnythingShape{Type: "point", Coords: []float64{c[0] * float64(width), c[1] * float64(height)}}
		default:
			continue
		}
		i, ok := at[label]
		if !ok {
			i = len(out)
			at[label] = i
			out = append(out, LocateAnythingLabel{Label: label})
		}
		out[i].Shapes = append(out[i].Shapes, s)
	}
	return out
}
