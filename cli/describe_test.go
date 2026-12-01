package cli

import "testing"

// Every command must stop at parseFlags (Describe panics otherwise), and
// the flags Light Studio relies on must be described with their types.
func TestDescribe(t *testing.T) {
	cmds := Describe()
	if len(cmds) != len(commands) {
		t.Fatalf("%d commands described, %d registered", len(cmds), len(commands))
	}
	by := map[string]CommandInfo{}
	for _, c := range cmds {
		by[c.Name] = c
	}
	flagOf := func(cmd, name string) FlagInfo {
		for _, f := range by[cmd].Flags {
			if f.Name == name {
				return f
			}
		}
		t.Fatalf("light %s has no -%s", cmd, name)
		return FlagInfo{}
	}
	for _, c := range []struct{ cmd, flag, typ, hint string }{
		{"image", "lora", "list", ""},
		{"image", "image", "list", "image"},
		{"image", "mixed16", "bool", ""},
		{"image", "steps", "int", ""},
		{"image", "guidance", "float", ""},
		{"image", "seed", "uint", ""},
		{"image", "device", "string", "device"},
		{"image", "o", "string", "out"},
		{"image", "out", "string", "out"},
		{"video", "vae", "string", "choice"},
		{"segment", "point", "list", ""},
		{"run", "temp", "float", ""},
	} {
		if f := flagOf(c.cmd, c.flag); f.Type != c.typ || f.Hint != c.hint {
			t.Errorf("light %s -%s: type %q hint %q, want %q %q", c.cmd, c.flag, f.Type, f.Hint, c.typ, c.hint)
		}
	}
	if f := flagOf("image", "out"); f.AliasOf != "o" {
		t.Errorf("light image -out: alias of %q, want o", f.AliasOf)
	}
	if f := flagOf("image", "o"); f.AliasOf != "" {
		t.Errorf("light image -o: alias of %q", f.AliasOf)
	}
	if a := by["image"].Args; len(a) != 2 || a[0].Kind != "repo" || a[1].Kind != "prompt" || !a[1].Optional {
		t.Errorf("light image arguments: %+v", a)
	}
	// Describing must leave the commands usable.
	if err := cmdCommands(nil); err != nil {
		t.Fatal(err)
	}
}
