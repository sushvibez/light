package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"reflect"
	"strings"
	"sync"
)

// Positional is one argument a command takes after its flags.
type Positional struct {
	Name string `json:"name"`
	// Kind tells a form what to offer: "model" (a catalog id, `light
	// list`), "repo" (a Hub repo or a folder), "image" (an image file),
	// "prompt" (free text, possibly long) or "text".
	Kind     string `json:"kind"`
	Optional bool   `json:"optional,omitempty"`
	Variadic bool   `json:"variadic,omitempty"`
	Help     string `json:"help,omitempty"`
}

// FlagInfo is one flag of a command.
type FlagInfo struct {
	Name string `json:"name"`
	// Type is "bool", "int", "uint", "float", "string" or "list" (a
	// repeatable flag: pass it once per value).
	Type    string `json:"type"`
	Default string `json:"default"`
	Help    string `json:"help"`
	// Hint narrows a string or list flag for a form: "device" (cpu, gpu,
	// webgpu), "image" (an image file to read), "file" (a file or folder
	// to read), "out" (a file to write), "choice" (one of Choices).
	Hint    string   `json:"hint,omitempty"`
	Choices []string `json:"choices,omitempty"`
	// AliasOf names the flag this one is another spelling of (light
	// image -out for -o): a form shows one of them.
	AliasOf string `json:"alias_of,omitempty"`
}

// CommandInfo describes one `light` command.
type CommandInfo struct {
	Name  string       `json:"name"`
	Usage string       `json:"usage"` // the arguments as the usage line shows them
	Help  string       `json:"help"`
	Args  []Positional `json:"args"`
	Flags []FlagInfo   `json:"flags"`
}

// errDescribed stops a command right after its flags are defined.
var errDescribed = errors.New("described")

var (
	describeMu sync.Mutex
	describing *[]FlagInfo
)

// parseFlags is fs.Parse, except under Describe, where it records the
// flag set and stops the command before it does anything.
func parseFlags(fs *flag.FlagSet, args []string) error {
	if describing != nil {
		seen := map[any]string{} // a flag's value: the first name it was seen under
		fs.VisitAll(func(f *flag.Flag) {
			fi := flagInfo(fs.Name(), f)
			if k := valueKey(f.Value); k != nil {
				if first, ok := seen[k]; ok {
					fi.AliasOf = first
				} else {
					seen[k] = f.Name
				}
			}
			*describing = append(*describing, fi)
		})
		return errDescribed
	}
	return fs.Parse(args)
}

// Flags that name a file by what the command does with it.
var (
	imageFlags = map[string]bool{"image": true, "mask": true, "control": true}
	fileFlags  = map[string]bool{"transformer": true, "text-encoder": true, "tokenizer": true, "weights": true, "backbone": true,
		"tatitok": true, "clip": true, "clip-tokenizer": true}
	outFlags = map[string]bool{"o": true, "out": true, "mesh": true, "cpuprofile": true}
)

// valueKey is what two names of one flag share: the variable behind the
// value (flag's own Value types are pointers to it); nil when not a pointer.
func valueKey(v flag.Value) any {
	if rv := reflect.ValueOf(v); rv.Kind() == reflect.Pointer {
		return rv.Pointer()
	}
	return nil
}

func flagInfo(cmd string, f *flag.Flag) FlagInfo {
	fi := FlagInfo{Name: f.Name, Default: f.DefValue, Help: f.Usage}
	switch t := fmt.Sprintf("%T", f.Value); {
	case t == "*flag.boolValue":
		fi.Type = "bool"
	case t == "*flag.intValue" || t == "*flag.int64Value":
		fi.Type = "int"
	case t == "*flag.uintValue" || t == "*flag.uint64Value":
		fi.Type = "uint"
	case t == "*flag.float64Value":
		fi.Type = "float"
	case t == "*flag.stringValue":
		fi.Type = "string"
	default: // the package's own Value types all append
		fi.Type, fi.Default = "list", ""
	}
	switch {
	case f.Name == "device" || f.Name == "encoder-device":
		fi.Hint, fi.Choices = "device", []string{"gpu", "cpu", "webgpu"}
	case f.Name == "devices":
		fi.Hint = "devices"
	case cmd == "video" && f.Name == "vae":
		fi.Hint, fi.Choices = "choice", []string{"auto", "bf16", "f32"}
	case cmd == "convert" && f.Name == "component":
		fi.Hint, fi.Choices = "choice", []string{"transformer", "text-encoder", "all"}
	case cmd == "convert" && f.Name == "scale":
		fi.Hint, fi.Choices = "choice", []string{"auto", "on", "off"}
	case cmd == "idol" && f.Name == "mode":
		fi.Hint, fi.Choices = "choice", []string{"synthetic", "real"}
	case imageFlags[f.Name] && fi.Type != "bool":
		fi.Hint = "image"
	case fileFlags[f.Name]:
		fi.Hint = "file"
	case outFlags[f.Name]:
		fi.Hint = "out"
	}
	return fi
}

// Describe returns every command with its arguments and flags, in the
// order `light help` lists them. Nothing is loaded or run: each command
// stops where it would parse its flags.
func Describe() []CommandInfo {
	describeMu.Lock()
	defer describeMu.Unlock()
	out := make([]CommandInfo, 0, len(commands))
	for _, c := range commands {
		ci := CommandInfo{Name: c.name, Usage: c.args, Help: c.help, Args: c.pos, Flags: []FlagInfo{}}
		if ci.Args == nil {
			ci.Args = []Positional{}
		}
		if c.name != "commands" {
			describing = &ci.Flags
			err := c.run(nil)
			describing = nil
			if !errors.Is(err, errDescribed) {
				panic(fmt.Sprintf("cli: command %q does not parse its flags through parseFlags (%v)", c.name, err))
			}
		} else {
			ci.Flags = append(ci.Flags, FlagInfo{Name: "json", Type: "bool", Default: "false", Help: "print the commands as JSON"})
		}
		out = append(out, ci)
	}
	return out
}

func cmdCommands(args []string) error {
	fs := flag.NewFlagSet("commands", flag.ContinueOnError)
	asJSON := fs.Bool("json", false, "print the commands as JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	cmds := Describe()
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(cmds)
	}
	for _, c := range cmds {
		fmt.Printf("light %s %s\n    %s\n", c.Name, c.Usage, c.Help)
		for _, f := range c.Flags {
			def := ""
			if f.Default != "" && f.Default != "false" && f.Default != "0" {
				def = " (default " + f.Default + ")"
			}
			fmt.Printf("    -%-16s %-6s %s%s\n", f.Name, f.Type, firstSentence(f.Help), def)
		}
	}
	return nil
}

func firstSentence(s string) string {
	if i := strings.IndexAny(s, ";("); i > 20 {
		s = strings.TrimSpace(s[:i])
	}
	if len(s) > 100 {
		s = s[:100] + "…"
	}
	return s
}
