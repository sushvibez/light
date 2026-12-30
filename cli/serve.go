package cli

import (
	"errors"
	"flag"
	"log"
	"net/http"
	"os"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

// cmdServe exposes the engine through an OpenAI-compatible HTTP API
// (/v1/chat/completions, /v1/completions, /v1/audio/transcriptions, /v1/audio/speech,
// /v1/embeddings, /v1/audio/conversations; models load on request or
// with -model / -tts). Requests may load only the -model / -tts models
// and models already fully cached; -allow-download lifts that (otherwise
// the process runs with the Hub in offline mode once started).
//
//	light serve -model qwen2.5-0.5b
//	curl localhost:8129/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	addr := fs.String("addr", "127.0.0.1:8129", "listen address")
	model := fs.String("model", "", "model to load at start (see `light list`), or a checkpoint folder")
	ttsRepo := fs.String("tts", "", "text-to-speech model for /v1/audio/speech: hexgrad/Kokoro-82M or a Parler-TTS repo (ai4bharat/indic-parler-tts)")
	ttsDev := fs.String("tts-device", "cpu", "device for the -tts model")
	allowDL := fs.Bool("allow-download", false, "let requests load models that are not cached yet (Hub downloads chosen by clients)")
	draft := fs.String("spec", "", specUsage)
	var mf modelFlags
	mf.register(fs)
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return errors.New("usage: light serve [-addr host:port] [-model <model>] [-tts <repo>] [-allow-download] [-spec off|auto|1|2|3] [-device gpu|cpu] [-dtype f32|bf16]")
	}
	rt := engine.NewRuntime()
	if err := rt.SetSpeculate(*draft); err != nil {
		return err
	}
	lim := engine.DefaultLimits
	lim.AllowDownload = *allowDL
	if *model != "" && models.IsTinyASRSpec(*model) {
		// TinyASR packs are .tzf files, not in the catalog
		lim.Allow = append(lim.Allow, *model)
		if _, err := rt.LoadSTT(engine.Spec{ID: *model, Repo: *model, Device: "cpu"}); err != nil {
			return err
		}
		log.Printf("loaded %s", rt.Describe())
	} else if *model != "" {
		entries, err := catalog()
		if err != nil {
			return err
		}
		e, err := resolve(entries, *model, nil)
		if fi, serr := os.Stat(*model); serr == nil && fi.IsDir() {
			e, err = resolveChat(entries, *model)
		}
		if err != nil {
			return err
		}
		spec := mf.spec(e)
		lim.Allow = append(lim.Allow, spec.ID)
		switch e.Kind {
		case "stt":
			_, err = rt.LoadSTT(spec)
		case "embedding":
			_, err = rt.LoadEmbedder(spec)
		case "speech":
			_, err = rt.LoadSpeech(spec)
		default:
			_, err = rt.Load(spec)
		}
		if err != nil {
			return err
		}
		log.Printf("loaded %s", rt.Describe())
	}
	if *ttsRepo != "" {
		t, err := rt.LoadTTS(engine.Spec{ID: *ttsRepo, Repo: *ttsRepo, Device: *ttsDev})
		if err != nil {
			return err
		}
		log.Printf("loaded %s", t.Describe())
		lim.Allow = append(lim.Allow, *ttsRepo)
	}
	if !*allowDL {
		// The startup models are in the cache now; from here on nothing a
		// client sends can reach the network.
		hub.SetOffline(true)
		log.Printf("downloads disabled: requests may use the startup models and fully cached ones (-allow-download to change)")
	}
	log.Printf("listening on http://%s/v1", *addr)
	return http.ListenAndServe(*addr, engine.OpenAIHandlerLimits(rt, lim))
}
