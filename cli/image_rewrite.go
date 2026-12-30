package cli

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
)

// promptRewriter expands light image's prompts with a chat model before
// they are encoded (-rewrite, /rewrite): the pipeline's official rewriter
// instruction (engine.RewriteStyleFor), greedy decoding, the result
// printed. The chat model loads for a rewrite and is freed after it
// (unless keep), so on a small GPU it never sits next to the text
// encoder; rewrites are cached by prompt, so a repeated prompt neither
// reloads it nor misses the pipeline's prompt cache (keyed on the final
// text).
type promptRewriter struct {
	class  string // the pipeline (model_index _class_name)
	device string // the chat model's device ("": as light run)
	keep   bool   // keep the chat model loaded between prompts
	tokens int    // reply budget (0: 512)
	msg    io.Writer

	on    bool
	model string // as given (catalog name, repo or folder)
	spec  engine.Spec
	rt    *engine.Runtime
	cache map[string]string // prompt (with the edit flag) → rewrite

	// gen replaces the chat model in tests.
	gen engine.Generator
	// style, when set, replaces the pipeline class's style (video
	// pipelines with their own rewriters).
	style func(edit bool) (engine.RewriteStyle, error)
}

// setModel resolves a chat model by catalog name, Hub repo or folder and
// turns rewriting on.
func (r *promptRewriter) setModel(name string) error {
	spec := engine.Spec{ID: name, Repo: name}
	if entries, err := catalog(); err == nil {
		if e, err := resolve(entries, name, chatKinds); err == nil {
			spec = (&modelFlags{device: r.device}).spec(e)
		} else if _, serr := os.Stat(name); serr != nil && !strings.Contains(name, "/") {
			return err
		}
	}
	if spec.Device == "" && r.device != "" {
		spec.Device = r.device
	}
	if r.rt != nil && r.spec.Repo != spec.Repo {
		_ = r.rt.Unload()
		r.rt = nil
	}
	r.model, r.spec, r.on = name, spec, true
	r.cache = map[string]string{}
	return nil
}

// rewrite returns prompt expanded (edit: the request has reference images).
func (r *promptRewriter) rewrite(prompt string, edit bool) (string, error) {
	if !r.on {
		return prompt, nil
	}
	key := fmt.Sprint(edit, "|", prompt)
	if out, ok := r.cache[key]; ok {
		fmt.Fprintf(r.msg, "rewritten prompt (cached): %s\n", out)
		return out, nil
	}
	g := r.gen
	if g == nil {
		if r.rt == nil {
			r.rt = engine.NewRuntime()
		}
		if r.rt.Model() == nil {
			t0 := time.Now()
			if _, err := r.rt.Load(r.spec); err != nil {
				r.rt = nil
				return "", fmt.Errorf("rewrite model %s: %w", r.model, err)
			}
			fmt.Fprintf(r.msg, "loaded %s for prompt rewriting in %.1f s\n", r.model, time.Since(t0).Seconds())
		}
		g = r.rt
	}
	st := engine.RewriteStyleFor(r.class, edit)
	if r.style != nil {
		var err error
		if st, err = r.style(edit); err != nil {
			return "", err
		}
	}
	t0 := time.Now()
	out, err := engine.RewritePrompt(context.Background(), g, st, prompt, r.tokens)
	if r.gen == nil && !r.keep {
		_ = r.rt.Unload() // free it before the text encoder loads
		r.rt = nil
		diffusion.ReleaseMemory()
	}
	if err != nil {
		return "", err
	}
	r.cache[key] = out
	fmt.Fprintf(r.msg, "rewritten prompt (%s, %.1f s): %s\n", st.Name, time.Since(t0).Seconds(), out)
	return out, nil
}

// command is /rewrite [on | off | MODEL].
func (r *promptRewriter) command(arg string) error {
	switch strings.ToLower(arg) {
	case "":
		if r.model == "" {
			fmt.Fprintln(r.msg, "rewrite: off (no chat model: /rewrite MODEL)")
		} else {
			fmt.Fprintf(r.msg, "rewrite: %s with %s (%s)\n", map[bool]string{true: "on", false: "off"}[r.on], r.model,
				engine.RewriteStyleFor(r.class, false).Name)
		}
	case "on":
		if r.model == "" {
			return errors.New("no chat model yet: /rewrite MODEL")
		}
		r.on = true
		fmt.Fprintf(r.msg, "rewrite: on with %s\n", r.model)
	case "off":
		r.on = false
		if r.rt != nil {
			_ = r.rt.Unload()
			r.rt = nil
		}
		fmt.Fprintln(r.msg, "rewrite: off")
	default:
		if err := r.setModel(arg); err != nil {
			return err
		}
		fmt.Fprintf(r.msg, "rewrite: on with %s (%s)\n", r.model, engine.RewriteStyleFor(r.class, false).Name)
	}
	return nil
}

// withRewrite wraps gen so each request's prompt goes through r first.
func withRewrite(gen imageGen, r *promptRewriter) imageGen {
	return func(req imageReq, onStep stepFunc) (diffusion.Image, error) {
		if r.on {
			p, err := r.rewrite(req.prompt, len(req.images) > 0)
			if err != nil {
				return diffusion.Image{}, err
			}
			req.prompt = p
		}
		return gen(req, onStep)
	}
}
