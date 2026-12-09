package models

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Florence-2's tasks, as its processor (processing_florence2.py) runs
// them: a task token becomes a fixed English prompt (some take an input:
// a caption, an expression or a region), and the answer is parsed by the
// task's kind. Coordinates are <loc_0> .. <loc_999> tokens, bins of a
// 1000 x 1000 grid over the image, dequantised to the bin centre in
// pixels as microsoft/Florence-2's BoxQuantizer does (floats;
// transformers' port truncates them to integers).

type florence2Task struct {
	prompt string // {input} is replaced by the task's input
	kind   string // text, boxes, proposals, grounding, ocr, polygons, boxes_or_polygons
}

var florence2Tasks = map[string]florence2Task{
	"<OCR>":                               {"What is the text in the image?", "text"},
	"<OCR_WITH_REGION>":                   {"What is the text in the image, with regions?", "ocr"},
	"<CAPTION>":                           {"What does the image describe?", "text"},
	"<DETAILED_CAPTION>":                  {"Describe in detail what is shown in the image.", "text"},
	"<MORE_DETAILED_CAPTION>":             {"Describe with a paragraph what is shown in the image.", "text"},
	"<OD>":                                {"Locate the objects with category name in the image.", "boxes"},
	"<DENSE_REGION_CAPTION>":              {"Locate the objects in the image, with their descriptions.", "boxes"},
	"<REGION_PROPOSAL>":                   {"Locate the region proposals in the image.", "proposals"},
	"<CAPTION_TO_PHRASE_GROUNDING>":       {"Locate the phrases in the caption: {input}", "grounding"},
	"<REFERRING_EXPRESSION_SEGMENTATION>": {"Locate {input} in the image with mask", "polygons"},
	"<REGION_TO_SEGMENTATION>":            {"What is the polygon mask of region {input}", "polygons"},
	"<OPEN_VOCABULARY_DETECTION>":         {"Locate {input} in the image.", "boxes_or_polygons"},
	"<REGION_TO_CATEGORY>":                {"What is the region {input}?", "text"},
	"<REGION_TO_DESCRIPTION>":             {"What does the region {input} describe?", "text"},
	"<REGION_TO_OCR>":                     {"What text is in the region {input}?", "text"},
}

// Florence2TaskAliases are short names for the task tokens.
var Florence2TaskAliases = map[string]string{
	"caption": "<CAPTION>", "detailed": "<DETAILED_CAPTION>", "more-detailed": "<MORE_DETAILED_CAPTION>",
	"od": "<OD>", "dense": "<DENSE_REGION_CAPTION>", "proposal": "<REGION_PROPOSAL>",
	"ocr": "<OCR>", "ocr-region": "<OCR_WITH_REGION>", "ground": "<CAPTION_TO_PHRASE_GROUNDING>",
	"refseg": "<REFERRING_EXPRESSION_SEGMENTATION>", "region-seg": "<REGION_TO_SEGMENTATION>",
	"ovd": "<OPEN_VOCABULARY_DETECTION>", "region-category": "<REGION_TO_CATEGORY>",
	"region-describe": "<REGION_TO_DESCRIPTION>", "region-ocr": "<REGION_TO_OCR>",
}

// Florence2TaskToken resolves an alias (od) or a task token (<OD>, case
// insensitive) to the token, and reports whether the task takes an input
// (a caption, an expression, or a region from Florence2Region).
func Florence2TaskToken(name string) (token string, input bool, err error) {
	t := strings.ToUpper(strings.TrimSpace(name))
	if a, ok := Florence2TaskAliases[strings.ToLower(name)]; ok {
		t = a
	} else if !strings.HasPrefix(t, "<") {
		t = "<" + t + ">"
	}
	task, ok := florence2Tasks[t]
	if !ok {
		names := make([]string, 0, len(Florence2TaskAliases))
		for a := range Florence2TaskAliases {
			names = append(names, a)
		}
		sort.Strings(names)
		return "", false, fmt.Errorf("florence2: unknown task %q (one of %s, or a task token such as <OD>)", name, strings.Join(names, ", "))
	}
	return t, strings.Contains(task.prompt, "{input}"), nil
}

// Florence2Prompt is the processor's prompt for a task token and its
// input (none for tasks without one).
func Florence2Prompt(token, input string) (string, error) {
	task, ok := florence2Tasks[token]
	if !ok {
		return "", fmt.Errorf("florence2: unknown task %q", token)
	}
	if !strings.Contains(task.prompt, "{input}") {
		if strings.TrimSpace(input) != "" {
			return "", fmt.Errorf("florence2: task %s takes no input", token)
		}
		return task.prompt, nil
	}
	if strings.TrimSpace(input) == "" {
		return "", fmt.Errorf("florence2: task %s needs an input", token)
	}
	return strings.ReplaceAll(task.prompt, "{input}", strings.TrimSpace(input)), nil
}

// Florence2Region is a pixel box (x0, y0, x1, y1) on a w x h image as the
// four location tokens the region tasks take (the processor's quantize:
// floor to a 1000-bin grid, clamped).
func Florence2Region(box [4]float64, w, h int) string {
	var b strings.Builder
	for i, v := range box {
		size := float64(w)
		if i%2 == 1 {
			size = float64(h)
		}
		q := min(max(math.Floor(v/(size/1000)), 0), 999)
		fmt.Fprintf(&b, "<loc_%d>", int(q))
	}
	return b.String()
}

// Florence2ExtraTokens are the tokens Florence2Processor adds to BART's
// tokenizer, in order: ids 50265 .. 51288 in microsoft/Florence-2-*
// (whose tokenizer.json lacks them).
func Florence2ExtraTokens() []string {
	t := []string{"<od>", "</od>", "<ocr>", "</ocr>"}
	for i := range 1000 {
		t = append(t, fmt.Sprintf("<loc_%d>", i))
	}
	return append(t, "<cap>", "</cap>", "<ncap>", "</ncap>", "<dcap>", "</dcap>", "<grounding>", "</grounding>",
		"<seg>", "</seg>", "<sep>", "<region_cap>", "</region_cap>", "<region_to_desciption>",
		"</region_to_desciption>", "<proposal>", "</proposal>", "<poly>", "</poly>", "<and>")
}

// Florence2Result is a parsed answer: Text for the text tasks, Boxes
// (x0, y0, x1, y1 in pixels) for detection, proposals and grounding,
// Quads (four x, y corners) for OCR with regions, Polygons (flat x, y
// lists) for segmentation.
type Florence2Result struct {
	Task     string             `json:"task"`
	Text     string             `json:"text,omitempty"`
	Boxes    []Florence2Box     `json:"boxes,omitempty"`
	Quads    []Florence2Quad    `json:"quads,omitempty"`
	Polygons []Florence2Polygon `json:"polygons,omitempty"`
}

type Florence2Box struct {
	Label string     `json:"label"`
	Box   [4]float64 `json:"box"`
}

type Florence2Quad struct {
	Text string     `json:"text"`
	Quad [8]float64 `json:"quad"`
}

type Florence2Polygon struct {
	Label    string      `json:"label"`
	Polygons [][]float64 `json:"polygons"`
}

var (
	f2LocRe      = regexp.MustCompile(`<loc_(\d+)>`)
	f2BoxRe      = regexp.MustCompile(`<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>`)
	f2PhraseRe   = regexp.MustCompile(`[^<]+(?:<loc_\d+>){4,}`)
	f2EmptyRe    = regexp.MustCompile(`(?:<loc_\d+>){4,}`)
	f2OCRRe      = regexp.MustCompile(`(.+?)<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>`)
	f2PolyTextRe = regexp.MustCompile(`[^<]+(?:<loc_\d+>|<sep>|<poly>|</poly>){4,}`)
	f2PolyAnyRe  = regexp.MustCompile(`(?:<loc_\d+>|<sep>|<poly>|</poly>){4,}`)
	f2PolyInstRe = regexp.MustCompile(`<poly>(.*?)</poly>`)
	f2PolyBoxRe  = regexp.MustCompile(`((?:<loc_\d+>)+)(?:<sep>|$)`)
	f2LeadLocRe  = regexp.MustCompile(`^<loc_\d+>`)
)

// florence2Grounding is the black list of phrases the grounding parser
// drops (pronouns and the like).
var florence2Grounding = map[string]bool{}

func init() {
	for _, w := range strings.Split("it,I,me,mine,you,your,yours,he,him,his,she,her,hers,they,them,their,theirs,"+
		"one,oneself,we,us,our,ours,its,myself,yourself,himself,herself,itself,ourselves,yourselves,themselves,"+
		"this,that,these,those,who,whom,whose,which,what,all,another,any,anybody,anyone,anything,each,"+
		"everybody,everyone,everything,few,many,nobody,none,several,some,somebody,someone,something,"+
		"each other,one another,the image,image,images,the,a,an,a group,other objects,lots,a set", ",") {
		florence2Grounding[w] = true
	}
}

// Florence2Parse parses the decoded answer (special tokens kept, as
// batch_decode(skip_special_tokens=False) gives it) of a task on a w x h
// image.
func Florence2Parse(token, text string, w, h int) (Florence2Result, error) {
	task, ok := florence2Tasks[token]
	if !ok {
		return Florence2Result{}, fmt.Errorf("florence2: unknown task %q", token)
	}
	r := Florence2Result{Task: token}
	t := strings.NewReplacer("<s>", "", "</s>", "", "<pad>", "").Replace(text)
	switch task.kind {
	case "text":
		r.Text = strings.TrimSpace(t)
	case "boxes":
		r.Boxes = florence2Boxes(t, w, h, false, false)
	case "proposals":
		r.Boxes = florence2Boxes(t, w, h, true, false)
	case "grounding":
		r.Boxes = florence2Boxes(t, w, h, false, true)
	case "ocr":
		for _, m := range f2OCRRe.FindAllStringSubmatch(t, -1) {
			var q Florence2Quad
			q.Text = strings.TrimSpace(m[1])
			for i := range 8 {
				size := w
				if i%2 == 1 {
					size = h
				}
				q.Quad[i] = florence2Dequant(m[2+i], size)
			}
			r.Quads = append(r.Quads, q)
		}
	case "polygons":
		r.Polygons = florence2Polygons(t, w, h, true)
	case "boxes_or_polygons":
		if strings.Contains(t, "<poly>") {
			r.Polygons = florence2Polygons(t, w, h, false)
		} else {
			r.Boxes = florence2Boxes(t, w, h, false, false)
		}
	}
	return r, nil
}

// florence2Dequant is a bin's centre in pixels (two decimals).
func florence2Dequant(bin string, size int) float64 {
	b, _ := strconv.Atoi(bin)
	return math.Round((float64(b)+0.5)*float64(size)/1000*100) / 100
}

// florence2Phrase is the text before the first of <od>, </od>, <box>,
// </box>, <bbox>, </bbox>, <loc_ and the extra markers, trimmed (the
// processor's ^\s*(.*?)(?=...) search); false when there is no marker or
// a line break inside the phrase.
func florence2Phrase(s string, extra ...string) (string, bool) {
	at := -1
	for _, m := range append([]string{"<od>", "</od>", "<box>", "</box>", "<bbox>", "</bbox>", "<loc_"}, extra...) {
		if i := strings.Index(s, m); i >= 0 && (at < 0 || i < at) {
			at = i
		}
	}
	if at < 0 {
		return "", false
	}
	p := strings.TrimLeft(s[:at], " \t\n\r\f\v")
	if strings.Contains(p, "\n") {
		return "", false
	}
	return strings.TrimSpace(p), true
}

func florence2ASCII(s string) string {
	return strings.Map(func(r rune) rune {
		if r < 128 {
			return r
		}
		return -1
	}, s)
}

// florence2Boxes is parse_description_with_bboxes (allowEmpty: the region
// proposals' label-less form) and, with grounding, the phrase-grounding
// parser (black-listed phrases dropped).
func florence2Boxes(t string, w, h int, allowEmpty, grounding bool) []Florence2Box {
	re := f2PhraseRe
	if allowEmpty {
		re = f2EmptyRe
	}
	var out []Florence2Box
	for _, pt := range re.FindAllString(t, -1) {
		s := strings.Replace(strings.Replace(pt, "<ground>", "", 1), "<obj>", "", 1)
		if s == "" && !allowEmpty {
			continue
		}
		phrase, ok := florence2Phrase(s)
		if !ok {
			continue
		}
		if grounding && florence2Grounding[phrase] {
			continue
		}
		phrase = florence2ASCII(phrase)
		for _, m := range f2BoxRe.FindAllStringSubmatch(pt, -1) {
			out = append(out, Florence2Box{Label: phrase, Box: [4]float64{
				florence2Dequant(m[1], w), florence2Dequant(m[2], h), florence2Dequant(m[3], w), florence2Dequant(m[4], h)}})
		}
	}
	return out
}

// florence2Polygons is parse_description_with_polygons: per phrase, the
// <poly> .. </poly> instances (or the whole phrase), each a list of
// <sep>-separated polygons of x, y location pairs.
func florence2Polygons(t string, w, h int, allowEmpty bool) []Florence2Polygon {
	re := f2PolyTextRe
	if allowEmpty {
		re = f2PolyAnyRe
	}
	var out []Florence2Polygon
	for _, pt := range re.FindAllString(t, -1) {
		s := f2LeadLocRe.ReplaceAllString(pt, "")
		if s == "" && !allowEmpty {
			continue
		}
		phrase, ok := florence2Phrase(s, "<poly>")
		if !ok {
			continue
		}
		insts := []string{pt}
		if strings.Contains(pt, "<poly>") && strings.Contains(pt, "</poly>") {
			insts = nil
			for _, m := range f2PolyInstRe.FindAllStringSubmatch(pt, -1) {
				insts = append(insts, m[1])
			}
		}
		for _, inst := range insts {
			ms := f2PolyBoxRe.FindAllStringSubmatch(inst, -1)
			if len(ms) == 0 {
				continue
			}
			p := Florence2Polygon{Label: phrase}
			for _, m := range ms {
				bins := f2LocRe.FindAllStringSubmatch(m[1], -1)
				bins = bins[:len(bins)/2*2]
				poly := make([]float64, len(bins))
				for i, b := range bins {
					size := w
					if i%2 == 1 {
						size = h
					}
					poly[i] = florence2Dequant(b[1], size)
				}
				p.Polygons = append(p.Polygons, poly)
			}
			out = append(out, p)
		}
	}
	return out
}
