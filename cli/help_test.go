package cli

import (
	"flag"
	"slices"
	"strings"
	"testing"
)

// helpFlagSets is every flag set of command c with its variant name ("" for
// the default set).
func helpFlagSets(c command) (names []string, sets []*flag.FlagSet) {
	names, sets = []string{""}, []*flag.FlagSet{captureFlags(func() error { return c.run(nil) })}
	if h := helpSpecs[c.name]; h != nil {
		for _, v := range h.variants {
			names, sets = append(names, v.name), append(sets, v.flags())
		}
	}
	return names, sets
}

// Every command has help: a section, a short summary, every flag in a
// group with a one-line help within flagHelpLimit, and no help entry for a
// flag that does not exist.
func TestHelpCoverage(t *testing.T) {
	for _, c := range commands {
		h := helpSpecs[c.name]
		if h == nil {
			t.Errorf("light %s: no help spec (cli/help_*.go)", c.name)
			continue
		}
		if !slices.Contains(sections, h.section) {
			t.Errorf("light %s: section %q is not one of %v", c.name, h.section, sections)
		}
		if h.summary == "" || len(h.summary) > summaryLimit {
			t.Errorf("light %s: summary of %d characters (1 to %d): %q", c.name, len(h.summary), summaryLimit, h.summary)
		}
		known := map[string]bool{}
		vnames, sets := helpFlagSets(c)
		for i, fs := range sets {
			for _, r := range flagRows(c.name, vnames[i], fs) {
				for _, n := range r.names {
					known[n] = true
					known[vnames[i]+"/"+n] = true
				}
				if groupOf(c.name, r.names[0]) == "" {
					t.Errorf("light %s %s-%s: in no flag group", c.name, vnames[i]+" ", r.names[0])
				}
				if len(r.line) > flagHelpLimit || strings.Contains(r.line, "\n") || r.line == "" {
					t.Errorf("light %s %s-%s: one-line help of %d characters (limit %d): %q", c.name, vnames[i]+" ", r.names[0], len(r.line), flagHelpLimit, r.line)
				}
			}
		}
		for k := range h.short {
			if !known[k] {
				t.Errorf("light %s: short help for -%s, which is no flag", c.name, k)
			}
		}
		for _, g := range h.groups {
			for _, n := range strings.Fields(g.flags) {
				if !known[n] {
					t.Errorf("light %s: group %q names -%s, which is no flag", c.name, g.name, n)
				}
			}
		}
		for _, tp := range h.topics {
			for _, n := range strings.Fields(tp.flags) {
				if !known[n] {
					t.Errorf("light %s: topic %q names -%s, which is no flag", c.name, tp.name, n)
				}
			}
		}
	}
}

// Every topic of every command renders, and so does -help-all.
func TestHelpTopicsRender(t *testing.T) {
	for _, c := range commands {
		fs := captureFlags(func() error { return c.run(nil) })
		for _, tp := range topicNames(c, fs) {
			var b strings.Builder
			if !writeTopic(&b, c, tp) || strings.TrimSpace(b.String()) == "" {
				t.Errorf("light help %s %s: nothing written", c.name, tp)
			}
		}
		var b strings.Builder
		writeFlagsHelp(&b, fs)
		if !strings.Contains(b.String(), "usage: light "+c.name) || !strings.Contains(b.String(), "light help "+c.name) {
			t.Errorf("light %s -h:\n%s", c.name, b.String())
		}
		var all strings.Builder
		writeHelpAll(&all, c, fs)
		fs.VisitAll(func(f *flag.Flag) {
			if !strings.Contains(all.String(), "-"+f.Name) {
				t.Errorf("light %s -help-all lacks -%s", c.name, f.Name)
			}
		})
	}
	var b strings.Builder
	if writeTopic(&b, commands[0], "no-such-topic") {
		t.Error("an unknown topic rendered")
	}
}

// light -h: one line a command and a header per section, in 80 columns;
// light image -h: short lines, far below the old 105 lines / 14 KB.
func TestHelpScreens(t *testing.T) {
	var top strings.Builder
	writeUsageTo(&top)
	lines := strings.Split(strings.TrimRight(top.String(), "\n"), "\n")
	if want := 4 + 2*len(sections) + len(commands); len(lines) != want {
		t.Errorf("light -h: %d lines, want %d:\n%s", len(lines), want, top.String())
	}
	for _, l := range lines {
		if len(l) > 80 {
			t.Errorf("light -h: line of %d characters: %q", len(l), l)
		}
	}
	c, _ := commandByName("image")
	var img strings.Builder
	writeFlagsHelp(&img, captureFlags(func() error { return c.run(nil) }))
	lines = strings.Split(strings.TrimRight(img.String(), "\n"), "\n")
	if len(lines) < 40 || len(lines) > 80 || img.Len() > 7000 {
		t.Errorf("light image -h: %d lines, %d bytes:\n%s", len(lines), img.Len(), img.String())
	}
	for _, l := range lines {
		if len(l) > 130 {
			t.Errorf("light image -h: line of %d characters: %q", len(l), l)
		}
	}
	for _, g := range []string{"\ncommon:\n", "\nmodel and weights:\n", "\ndevice, memory and speed:\n", "\nbatch:\n", "light help image <topic>"} {
		if !strings.Contains(img.String(), g) {
			t.Errorf("light image -h lacks %q", g)
		}
	}
}

// The flag help moved nowhere: light help image flags has every flag's
// full help, and a topic page the full help of the flags it names.
func TestHelpKeepsFullText(t *testing.T) {
	c, _ := commandByName("image")
	fs := captureFlags(func() error { return c.run(nil) })
	var b strings.Builder
	writeTopic(&b, c, "flags")
	norm := func(s string) string { return strings.Join(strings.Fields(s), " ") }
	got := norm(b.String())
	for _, r := range flagRows("image", "", fs) { // -out's help is "the same as -o"
		if !strings.Contains(got, norm(r.full)) {
			t.Errorf("light help image flags lacks -%s's help", r.names[0])
		}
	}
	var fp8 strings.Builder
	writeTopic(&fp8, c, "fp8")
	if f := fs.Lookup("fp8"); !strings.Contains(norm(fp8.String()), norm(f.Usage)) {
		t.Errorf("light help image fp8 lacks -fp8's help:\n%s", fp8.String())
	}
}
