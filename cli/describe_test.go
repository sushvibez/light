package cli

import (
	"slices"
	"testing"
)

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
		{"image", "ip-image", "string", "image"},
		{"image", "true-cfg", "float", ""},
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
	// light video: the Wan, LTX-2, MiniMax-H3, Kandinsky 6, PAN 2, Vidu S3, Helios, HunyuanVideo 1.5 and SkyReels-V2 flag sets, by variant; a
	// flag shared verbatim is listed once, one that differs once per variant.
	if v := by["video"].Variants; !slices.Equal(v, []string{"wan", "ltx2", "minimax-h3", "kandinsky6", "pan2", "vidu-s3", "helios", "hunyuanvideo-1.5", "skyreels-v2"}) {
		t.Errorf("light video variants %v", v)
	}
	variantFlag := func(cmd, name, variant string) *FlagInfo {
		var hit *FlagInfo
		for i, f := range by[cmd].Flags {
			if f.Name == name && slices.Contains(f.Variants, variant) {
				if hit != nil {
					t.Errorf("light %s -%s listed twice for %s", cmd, name, variant)
				}
				hit = &by[cmd].Flags[i]
			}
		}
		return hit
	}
	for _, c := range []struct{ name, variant, typ, def string }{
		{"guidance2", "wan", "float", "0"},
		{"audio-guidance", "ltx2", "float", "0"},
		{"distilled", "ltx2", "bool", "false"},
		{"width", "ltx2", "int", "768"},
		{"stream", "ltx2", "string", "auto"},
		{"host-adaln", "minimax-h3", "bool", "false"},
		{"last-image", "minimax-h3", "string", ""},
		{"stream", "minimax-h3", "int", "-1"},
		{"ff-rows", "minimax-h3", "int", "0"},
		{"lora", "minimax-h3", "list", ""},
		{"ref-size", "minimax-h3", "int", "0"},
		{"schedule", "minimax-h3", "string", ""},
		{"video-shift", "minimax-h3", "float", "0"},
		{"audio-shift", "minimax-h3", "float", "0"},
		{"seed", "minimax-h3", "uint", "0"},
	} {
		f := variantFlag("video", c.name, c.variant)
		if f == nil {
			t.Errorf("light video (%s) has no -%s", c.variant, c.name)
		} else if f.Type != c.typ || f.Default != c.def {
			t.Errorf("light video (%s) -%s: %s default %q, want %s %q", c.variant, c.name, f.Type, f.Default, c.typ, c.def)
		}
	}
	if f := variantFlag("video", "seed", "wan"); f == nil || len(f.Variants) != 5 {
		t.Errorf("light video -seed (the same for Wan, LTX-2, MiniMax-H3, Helios and SkyReels-V2) should be listed once for them: %+v", f)
	}
	if f := variantFlag("video", "last-image", "minimax-h3"); f != nil && f.Hint != "image" {
		t.Errorf("light video -last-image: hint %q, want image", f.Hint)
	}
	if variantFlag("video", "guidance2", "ltx2") != nil || variantFlag("video", "host-adaln", "wan") != nil {
		t.Error("light video lists a flag under a variant that lacks it")
	}
	for _, c := range cmds {
		if c.Name != "video" && len(c.Variants) > 0 {
			t.Errorf("light %s has variants %v", c.Name, c.Variants)
		}
	}
	// Describing must leave the commands usable.
	if err := cmdCommands(nil); err != nil {
		t.Fatal(err)
	}
}
