package cli

// The help screens: `light` / `light help` (one line a command, by section),
// `light <command> -h` (usage, a short description and the flags grouped by
// topic, one short line each), `light help <command> <topic>` (the detail:
// the pipelines, CSV columns, precision notes, every flag in full) and
// `light <command> -help-all` (everything at once, for scripts and agents).
//
// A command's help is data: a cmdHelp in helpSpecs (the help_*.go files)
// with its section, summary, flag groups, the one-line help of each flag
// whose full help is longer than flagHelpLimit, and its topic pages. The
// flags themselves, their full help and the usage text (setUsage) stay in
// the command's own file.

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"sync"
)

// flagHelpLimit is the longest one-line flag help `light <command> -h`
// shows; a flag whose full help is longer has a short line in cmdHelp.short.
const flagHelpLimit = 100

// cmdHelp is one command's help.
type cmdHelp struct {
	section string // the section of `light help` it is listed under (sections)
	summary string // its line in `light help`, at most summaryLimit characters
	desc    string // the lines under the usage in `light <command> -h` (default: the command's help, wrapped)
	usage   string // with overview: the usage lines of `light <command> -h`
	// groups assigns the flags that sharedGroups does not (or that go
	// elsewhere for this command) to named groups, shown in this order
	// after "common" and before the shared groups.
	groups []flagGroup
	// short is the one-line help of each flag whose full help is longer
	// than flagHelpLimit, by name, or by "variant/name" for one variant.
	short  map[string]string
	topics []helpTopic
	// variants are the command's other flag sets, each also a topic (light
	// video's pipelines, light restyle's video mode).
	variants []helpVariant
	// overview: `light <command> -h` lists the variants instead of the
	// default flag set's flags (light video).
	overview bool
}

// flagGroup names a group and its flags, space-separated.
type flagGroup struct{ name, flags string }

// helpTopic is a page of `light help <command> <topic>`.
type helpTopic struct {
	name, summary, text string
	flags               string // flags whose full help follows the text, space-separated
}

// writeTopicPage writes a topic: its text, then its flags in full.
func writeTopicPage(w io.Writer, c command, fs *flag.FlagSet, t helpTopic) {
	fmt.Fprintln(w, strings.TrimSpace(t.text))
	if t.flags == "" {
		return
	}
	fmt.Fprintln(w, "\nflags:")
	rows := flagRows(c.name, "", fs)
	for _, n := range strings.Fields(t.flags) {
		for _, r := range rows {
			if slices.Contains(r.names, n) {
				fmt.Fprintf(w, "  -%s%s\n", strings.Join(r.names, ", -"), defaultNote(r))
				fmt.Fprint(w, wrap(r.full, 96, "      "))
			}
		}
	}
}

// helpVariant is one more flag set of a command.
type helpVariant struct {
	name, summary string
	flags         func() *flag.FlagSet
}

const summaryLimit = 66

// The standard groups, and the flags of every command that go in them
// unless the command's own groups say otherwise.
const (
	groupCommon   = "common"
	groupModel    = "model and weights"
	groupSpeed    = "device, memory and speed"
	groupBatch    = "batch"
	groupAdvanced = "advanced"
)

var sharedGroups = func() map[string]string {
	m := map[string]string{}
	for g, names := range map[string]string{
		groupCommon: "o out seed steps width height frames fps prompt negative guidance cfg json list " +
			"duration seconds size language lang voice text strength image mask",
		groupModel: "model repo weights transformer transformer2 text-encoder tokenizer lora lora2 lora-scale " +
			"revision ckpt checkpoint backbone",
		groupSpeed: "device devices encoder-device f32 bf16 fp16 16bit fp8 nvfp4 dtype stream stream-slots " +
			"stream-encoder keep-loaded host-cache native-fp mixed16 quantized conv16",
		groupBatch:    "batch batch-sep",
		groupAdvanced: "cpuprofile bench bench-size verbose",
	} {
		for _, n := range strings.Fields(names) {
			m[n] = g
		}
	}
	return m
}()

// sections orders `light help`.
var sections = []string{"models and chat", "text", "image", "video", "audio and speech", "3D and motion", "vision", "tools"}

var helpSpecs = map[string]*cmdHelp{}

// addHelp registers a command's help (from the help_*.go init functions).
func addHelp(name string, h *cmdHelp) {
	if helpSpecs[name] != nil {
		panic("cli: two help specs for " + name)
	}
	helpSpecs[name] = h
}

// usageText is what setUsage registered for a flag set.
type usageText struct {
	variant string
	usage   string // the "usage: light ..." lines
	about   string // the paragraphs after them (the about topic)
}

var (
	usageMu sync.Mutex
	usages  = map[*flag.FlagSet]usageText{}
)

// setUsage registers a flag set's usage text: its first paragraph, the
// "usage: light ..." lines, heads `light <command> -h`; the paragraphs after
// it are the command's about topic (`light help <command> about`). A
// trailing "flags:" line is dropped.
func setUsage(fs *flag.FlagSet, text string) { setVariantUsage(fs, "", text) }

// setVariantUsage is setUsage for one of a command's variants (light
// video's pipelines).
func setVariantUsage(fs *flag.FlagSet, variant, text string) {
	text = strings.TrimSpace(text)
	text = strings.TrimSpace(strings.TrimSuffix(text, "flags:"))
	u := usageText{variant: variant, usage: text}
	if i := strings.Index(text, "\n\n"); i >= 0 {
		u.usage, u.about = text[:i], strings.TrimSpace(text[i+2:])
	}
	usageMu.Lock()
	usages[fs] = u
	usageMu.Unlock()
	fs.Usage = func() { writeFlagsHelp(os.Stderr, fs) }
}

func usageOf(fs *flag.FlagSet) usageText {
	usageMu.Lock()
	defer usageMu.Unlock()
	return usages[fs]
}

// capturing, under captureFlags, receives the flag set parseFlags is given
// instead of parsing it.
var capturing func(*flag.FlagSet)

// captureFlags runs a command's flag definitions (run with no arguments)
// and returns its flag set, nothing parsed or run.
func captureFlags(run func() error) *flag.FlagSet {
	describeMu.Lock()
	defer describeMu.Unlock()
	var got *flag.FlagSet
	capturing = func(fs *flag.FlagSet) { got = fs }
	err := run()
	capturing = nil
	if !errors.Is(err, errDescribed) || got == nil {
		panic(fmt.Sprintf("cli: no flag set captured (%v)", err))
	}
	return got
}

func commandByName(name string) (command, bool) {
	for _, c := range commands {
		if c.name == name {
			return c, true
		}
	}
	return command{}, false
}

// wantsHelpAll reports whether args ask for -help-all.
func wantsHelpAll(args []string) bool {
	for _, a := range args {
		if a == "--" {
			return false
		}
		if a == "-help-all" || a == "--help-all" {
			return true
		}
	}
	return false
}

// flagRow is one flag as the help shows it.
type flagRow struct {
	names      []string // the flag and its other spellings (-o, -out)
	typ, def   string
	full, line string // the full help and the one line
}

// flagRows lists fs's flags (aliases folded into the first name) for
// command cmd, variant v.
func flagRows(cmd, v string, fs *flag.FlagSet) []flagRow {
	if v == "" { // light video's default set is its wan variant
		v = usageOf(fs).variant
	}
	var rows []flagRow
	seen := map[any]int{}
	fs.VisitAll(func(f *flag.Flag) {
		if k := valueKey(f.Value); k != nil {
			if i, ok := seen[k]; ok {
				rows[i].names = append(rows[i].names, f.Name)
				return
			}
			seen[k] = len(rows)
		}
		fi := flagInfo(fs.Name(), f)
		r := flagRow{names: []string{f.Name}, typ: fi.Type, def: fi.Default, full: f.Usage, line: f.Usage}
		if s := shortHelp(cmd, v, f.Name); s != "" {
			r.line = s
		}
		rows = append(rows, r)
	})
	return rows
}

// shortHelp is the registered one-line help of a flag, or "".
func shortHelp(cmd, v, name string) string {
	h := helpSpecs[cmd]
	if h == nil {
		return ""
	}
	if s, ok := h.short[v+"/"+name]; ok && v != "" {
		return s
	}
	return h.short[name]
}

// groupOf is the group of a flag of command cmd ("" when none).
func groupOf(cmd, name string) string {
	if h := helpSpecs[cmd]; h != nil {
		for _, g := range h.groups {
			if slices.Contains(strings.Fields(g.flags), name) {
				return g.name
			}
		}
	}
	return sharedGroups[name]
}

// groupOrder is the order of the groups of command cmd.
func groupOrder(cmd string) []string {
	order := []string{groupCommon}
	if h := helpSpecs[cmd]; h != nil {
		for _, g := range h.groups {
			if !slices.Contains(order, g.name) && !isSharedGroup(g.name) {
				order = append(order, g.name)
			}
		}
	}
	return append(order, groupModel, groupSpeed, groupBatch, groupAdvanced)
}

func isSharedGroup(g string) bool {
	return g == groupCommon || g == groupModel || g == groupSpeed || g == groupBatch || g == groupAdvanced
}

// writeGroups writes fs's flags by group: one line each, or (full) the
// whole help under the flag.
func writeGroups(w io.Writer, cmd, v string, fs *flag.FlagSet, full bool) {
	rows := flagRows(cmd, v, fs)
	for _, g := range groupOrder(cmd) {
		var in []flagRow
		for _, r := range rows {
			if groupOf(cmd, r.names[0]) == g {
				in = append(in, r)
			}
		}
		if len(in) == 0 {
			continue
		}
		fmt.Fprintf(w, "\n%s:\n", g)
		for _, r := range in {
			head := "-" + strings.Join(r.names, ", -")
			if r.typ != "bool" {
				head += " " + typeWord(r.typ)
			}
			def := defaultNote(r)
			if full {
				fmt.Fprintf(w, "  %s%s\n", head, def)
				fmt.Fprint(w, wrap(r.full, 96, "      "))
				continue
			}
			if len(head) <= 22 {
				fmt.Fprintf(w, "  %-22s %s%s\n", head, r.line, def)
			} else {
				fmt.Fprintf(w, "  %s\n  %-22s %s%s\n", head, "", r.line, def)
			}
		}
	}
	// Flags no group takes (a test keeps this empty) still show.
	var rest []flagRow
	for _, r := range rows {
		if groupOf(cmd, r.names[0]) == "" {
			rest = append(rest, r)
		}
	}
	if len(rest) > 0 {
		fmt.Fprintf(w, "\nother:\n")
		for _, r := range rest {
			fmt.Fprintf(w, "  -%s  %s\n", strings.Join(r.names, ", -"), r.line)
		}
	}
}

func typeWord(t string) string {
	switch t {
	case "list":
		return "value"
	case "uint":
		return "int"
	}
	return t
}

// defaultNote is " (default x)" for a flag whose default is not its zero.
func defaultNote(r flagRow) string {
	switch r.def {
	case "", "0", "false", "[]":
		return ""
	}
	if r.typ == "string" {
		return fmt.Sprintf(" (default %q)", r.def)
	}
	return " (default " + r.def + ")"
}

// wrap breaks s into lines of at most width characters (words longer
// than that stay whole), each after indent; s's own line breaks stay.
func wrap(s string, width int, indent string) string {
	var b strings.Builder
	for _, para := range strings.Split(s, "\n") {
		line := indent
		for _, word := range strings.Fields(para) {
			if len(line) > len(indent) && len(line)+1+len(word) > width {
				b.WriteString(strings.TrimRight(line, " ") + "\n")
				line = indent
			}
			if len(line) > len(indent) {
				line += " "
			}
			line += word
		}
		b.WriteString(strings.TrimRight(line, " ") + "\n")
	}
	return b.String()
}

// writeUsage writes fs's usage lines (or the command table's).
func writeUsage(w io.Writer, c command, u usageText) {
	if u.usage != "" {
		fmt.Fprintln(w, u.usage)
		return
	}
	fmt.Fprintf(w, "usage: light %s %s\n", c.name, c.args)
}

// writeDesc writes the short description of `light <command> -h`.
func writeDesc(w io.Writer, c command) {
	d := c.help
	if h := helpSpecs[c.name]; h != nil && h.desc != "" {
		d = h.desc
	}
	fmt.Fprint(w, "\n"+wrap(strings.ReplaceAll(d, "\n", " "), 80, "")) // one paragraph
}

// topicNames lists the topics of a command, as `light help <command>
// <topic>` takes them.
func topicNames(c command, fs *flag.FlagSet) []string {
	var out []string
	if aboutOf(fs) != "" {
		out = append(out, "about")
	}
	if h := helpSpecs[c.name]; h != nil {
		for _, t := range h.topics {
			out = append(out, t.name)
		}
		for _, v := range h.variants {
			out = append(out, v.name)
		}
	}
	return append(out, "flags", "all")
}

func writeMore(w io.Writer, c command, fs *flag.FlagSet) {
	fmt.Fprintf(w, "\nmore: light help %s <topic>   topics: %s\n", c.name, strings.Join(topicNames(c, fs), ", "))
	fmt.Fprintf(w, "      light %s -help-all   everything, every flag in full\n", c.name)
}

// writeFlagsHelp is `light <command> -h` for flag set fs.
func writeFlagsHelp(w io.Writer, fs *flag.FlagSet) {
	u := usageOf(fs)
	c, ok := commandByName(fs.Name())
	if !ok {
		fs.SetOutput(w)
		fs.PrintDefaults()
		return
	}
	h := helpSpecs[c.name]
	overview := h != nil && h.overview
	if u.variant != "" && !(overview && u.variant == h.variants[0].name) {
		writeUsage(w, c, u)
		writeGroups(w, c.name, u.variant, fs, false)
		fmt.Fprintf(w, "\nmore: light help %s %s   the pipeline's notes; light help %s topics\n", c.name, u.variant, c.name)
		return
	}
	if overview && h.usage != "" {
		fmt.Fprintln(w, h.usage)
	} else {
		writeUsage(w, c, u)
	}
	writeDesc(w, c)
	if overview {
		writeVariantList(w, c, h)
	} else {
		writeGroups(w, c.name, "", fs, false)
	}
	writeMore(w, c, fs)
}

// aboutOf is the about topic of a command whose default flag set is fs.
func aboutOf(fs *flag.FlagSet) string {
	if u := usageOf(fs); u.variant == "" {
		return u.about
	}
	return ""
}

func writeVariantList(w io.Writer, c command, h *cmdHelp) {
	fmt.Fprintf(w, "\npipelines (their flags: light help %s <pipeline>):\n", c.name)
	for _, v := range h.variants {
		fmt.Fprintf(w, "  %-17s %s\n", v.name, v.summary)
	}
}

// writeVariant is the page of one variant: its usage, notes and flags.
func writeVariant(w io.Writer, c command, v helpVariant, full bool) {
	fs := v.flags()
	u := usageOf(fs)
	writeUsage(w, c, u)
	if u.about != "" {
		fmt.Fprint(w, "\n"+u.about+"\n")
	}
	writeGroups(w, c.name, v.name, fs, full)
}

// writeTopic writes topic t of command c; false if c has no such topic.
func writeTopic(w io.Writer, c command, t string) bool {
	h := helpSpecs[c.name]
	fs := captureFlags(func() error { return c.run(nil) })
	switch t {
	case "about":
		if a := aboutOf(fs); a != "" {
			fmt.Fprintln(w, a)
			return true
		}
		return false
	case "flags":
		writeUsage(w, c, usageOf(fs))
		if h != nil && h.overview {
			for _, v := range h.variants {
				fmt.Fprintf(w, "\n==== %s: %s\n", v.name, v.summary)
				writeGroups(w, c.name, v.name, v.flags(), true)
			}
			return true
		}
		writeGroups(w, c.name, "", fs, true)
		if h != nil {
			for _, v := range h.variants {
				fmt.Fprintf(w, "\n==== %s: %s\n", v.name, v.summary)
				writeGroups(w, c.name, v.name, v.flags(), true)
			}
		}
		return true
	case "all":
		writeHelpAll(w, c, fs)
		return true
	}
	if h == nil {
		return false
	}
	for _, tp := range h.topics {
		if tp.name == t {
			writeTopicPage(w, c, fs, tp)
			return true
		}
	}
	for _, v := range h.variants {
		if v.name == t {
			writeVariant(w, c, v, false)
			return true
		}
	}
	return false
}

// writeHelpAll is `light <command> -help-all`: the usage, description,
// notes, every topic and every flag in full.
func writeHelpAll(w io.Writer, c command, fs *flag.FlagSet) {
	h := helpSpecs[c.name]
	if h != nil && h.overview && h.usage != "" {
		fmt.Fprintln(w, h.usage)
	} else {
		writeUsage(w, c, usageOf(fs))
	}
	writeDesc(w, c)
	if a := aboutOf(fs); a != "" {
		fmt.Fprint(w, "\n"+a+"\n")
	}
	if h != nil {
		for _, t := range h.topics { // their flags are in the flags section below
			fmt.Fprintf(w, "\n==== %s: %s\n\n%s\n", t.name, t.summary, strings.TrimSpace(t.text))
		}
	}
	if h == nil || !h.overview {
		fmt.Fprintf(w, "\n==== flags\n")
		writeGroups(w, c.name, "", fs, true)
	}
	if h != nil {
		for _, v := range h.variants {
			fmt.Fprintf(w, "\n==== %s: %s\n\n", v.name, v.summary)
			writeVariant(w, c, v, true)
		}
	}
}

// writeTopicList is `light help <command> topics`-style: each topic with
// what it holds.
func writeTopicList(w io.Writer, c command, fs *flag.FlagSet) {
	h := helpSpecs[c.name]
	fmt.Fprintf(w, "topics of light %s (light help %s <topic>):\n", c.name, c.name)
	if aboutOf(fs) != "" {
		fmt.Fprintf(w, "  %-17s %s\n", "about", "what the command does, in full")
	}
	if h != nil {
		for _, t := range h.topics {
			fmt.Fprintf(w, "  %-17s %s\n", t.name, t.summary)
		}
		for _, v := range h.variants {
			fmt.Fprintf(w, "  %-17s %s\n", v.name, v.summary)
		}
	}
	fmt.Fprintf(w, "  %-17s %s\n  %-17s %s\n", "flags", "every flag with its full help", "all", "everything above (light "+c.name+" -help-all)")
}

// usage is `light help`: every command by section, one line each.
func usage() { writeUsageTo(os.Stderr) }

func writeUsageTo(w io.Writer) {
	fmt.Fprintln(w, "usage: light                             interactive shell (/help inside)")
	fmt.Fprintln(w, "       light <command> [flags] [args]")
	fmt.Fprintln(w, "       light <command> -h                usage and flags by group")
	fmt.Fprintln(w, "       light help <command> [topic]      the detail: models, batch, fp8, ...")
	for _, s := range sections {
		fmt.Fprintf(w, "\n%s:\n", s)
		for _, c := range commands {
			if h := helpSpecs[c.name]; h != nil && h.section == s {
				fmt.Fprintf(w, "  %-11s %s\n", c.name, h.summary)
			}
		}
	}
	for _, c := range commands { // a command without help still shows
		if helpSpecs[c.name] == nil {
			fmt.Fprintf(w, "  %-11s %s\n", c.name, c.help)
		}
	}
}

// cmdHelpCommand is `light help [command [topic]]`.
func cmdHelpCommand(args []string) int {
	if len(args) == 0 {
		writeUsageTo(os.Stdout)
		return 0
	}
	c, ok := commandByName(args[0])
	if !ok {
		fmt.Fprintf(os.Stderr, "light help: unknown command %q\n\n", args[0])
		usage()
		return 2
	}
	if len(args) == 1 {
		writeFlagsHelp(os.Stdout, captureFlags(func() error { return c.run(nil) }))
		return 0
	}
	if args[1] == "topics" {
		writeTopicList(os.Stdout, c, captureFlags(func() error { return c.run(nil) }))
		return 0
	}
	if !writeTopic(os.Stdout, c, args[1]) {
		fmt.Fprintf(os.Stderr, "light help %s: no topic %q\n\n", c.name, args[1])
		writeTopicList(os.Stderr, c, captureFlags(func() error { return c.run(nil) }))
		return 2
	}
	return 0
}
