package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"

	"github.com/sushvibez/light/diffusion"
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
	// Short is Help in one line, when Help is longer (what `light
	// <command> -h` shows).
	Short string `json:"short,omitempty"`
	// Hint narrows a string or list flag for a form: "device" (cpu, gpu,
	// webgpu), "image" (an image file to read), "file" (a file or folder
	// to read), "out" (a file to write), "choice" (one of Choices).
	Hint    string   `json:"hint,omitempty"`
	Choices []string `json:"choices,omitempty"`
	// AliasOf names the flag this one is another spelling of (light
	// image -out for -o): a form shows one of them.
	AliasOf string `json:"alias_of,omitempty"`
	// Variants, for a command whose flags depend on the model it is given
	// (CommandInfo.Variants), are the variants this flag belongs to; a
	// name can appear once per variant with another type, default or
	// help. Empty: the command has one set of flags.
	Variants []string `json:"variants,omitempty"`
}

// CommandInfo describes one `light` command.
type CommandInfo struct {
	Name  string       `json:"name"`
	Usage string       `json:"usage"` // the arguments as the usage line shows them
	Help  string       `json:"help"`
	Args  []Positional `json:"args"`
	Flags []FlagInfo   `json:"flags"`
	// Variants lists the flag sets of a command that picks them by the
	// model it is given (light video: "wan" for the WanPipeline repos,
	// "ltx2" for LTX2Pipeline, "minimax-h3" for MiniMax-H3), in order;
	// FlagInfo.Variants says which flags belong to which.
	Variants []string `json:"variants,omitempty"`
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
	if capturing != nil { // light help <command>: cli/help.go
		capturing(fs)
		return errDescribed
	}
	if wantsHelpAll(args) {
		if c, ok := commandByName(fs.Name()); ok {
			writeHelpAll(os.Stdout, c, fs)
			return flag.ErrHelp
		}
	}
	// -h and a flag error print the grouped help (cli/help.go): asked-for
	// help on stdout, so it pipes, and after an error on stderr.
	fs.Usage = func() { writeFlagsHelp(os.Stderr, fs) }
	for _, a := range args {
		if a == "--" {
			break
		}
		if a == "-h" || a == "-help" || a == "--help" || a == "--h" {
			fs.Usage = func() { writeFlagsHelp(os.Stdout, fs) }
			break
		}
	}
	if err := fs.Parse(args); err != nil {
		return err
	}
	return makeOutDir(fs)
}

// makeOutDir makes the folder that a -o given on the command line goes in,
// before anything loads: a path that cannot be written fails at once and not
// after the work.
func makeOutDir(fs *flag.FlagSet) (err error) {
	fs.Visit(func(f *flag.Flag) {
		if dir := filepath.Dir(f.Value.String()); f.Name == "o" && f.Value.String() != "" && dir != "." {
			if e := os.MkdirAll(dir, 0o755); e != nil {
				err = fmt.Errorf("-o: %w", e)
			}
		}
	})
	return err
}

// Flags that name a file by what the command does with it.
var (
	imageFlags = map[string]bool{"image": true, "mask": true, "control": true, "last-image": true, "ip-image": true}
	fileFlags  = map[string]bool{"transformer": true, "text-encoder": true, "tokenizer": true, "weights": true, "backbone": true,
		"tatitok": true, "clip": true, "clip-tokenizer": true, "points": true, "batch": true}
	outFlags = map[string]bool{"o": true, "out": true, "mesh": true, "cpuprofile": true, "pca": true}
)

// flagVariant is one of a command's model-dependent flag sets.
type flagVariant struct {
	name string
	fs   *flag.FlagSet
}

// describeVariants is parseFlags for a command with several flag sets
// under Describe: each flag of each set, a flag shared verbatim (type,
// default, help) by several sets listed once with all their names. It
// always returns errDescribed.
func describeVariants(vs ...flagVariant) error {
	var out []FlagInfo
	for _, v := range vs {
		seen := map[any]string{}
		v.fs.VisitAll(func(f *flag.Flag) {
			fi := flagInfo(v.fs.Name(), f)
			fi.Short = shortHelp(v.fs.Name(), v.name, f.Name)
			if k := valueKey(f.Value); k != nil {
				if first, ok := seen[k]; ok {
					fi.AliasOf = first
				} else {
					seen[k] = f.Name
				}
			}
			for i := range out {
				o := &out[i]
				if o.Name == fi.Name && o.Type == fi.Type && o.Default == fi.Default && o.Help == fi.Help && o.AliasOf == fi.AliasOf {
					o.Variants = append(o.Variants, v.name)
					return
				}
			}
			fi.Variants = []string{v.name}
			out = append(out, fi)
		})
	}
	*describing = append(*describing, out...)
	return errDescribed
}

// valueKey is what two names of one flag share: the variable behind the
// value (flag's own Value types are pointers to it); nil when not a pointer.
func valueKey(v flag.Value) any {
	if rv := reflect.ValueOf(v); rv.Kind() == reflect.Pointer {
		return rv.Pointer()
	}
	return nil
}

func flagInfo(cmd string, f *flag.Flag) FlagInfo {
	fi := FlagInfo{Name: f.Name, Default: f.DefValue, Help: f.Usage, Short: shortHelp(cmd, "", f.Name)}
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
	case cmd == "video" && f.Name == "schedule":
		fi.Hint, fi.Choices = "choice", diffusion.MiniMaxH3Schedules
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
			for _, f := range ci.Flags {
				for _, v := range f.Variants {
					if !slices.Contains(ci.Variants, v) {
						ci.Variants = append(ci.Variants, v)
					}
				}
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
	if err := parseFlags(fs, args); err != nil {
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
			vs := ""
			if len(f.Variants) > 0 && len(f.Variants) < len(c.Variants) {
				vs = " [" + strings.Join(f.Variants, ", ") + "]"
			}
			fmt.Printf("    -%-16s %-6s %s%s%s\n", f.Name, f.Type, firstSentence(f.Help), def, vs)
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
