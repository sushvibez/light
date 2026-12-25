package models

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/sushvibez/light/hub"
)

// NeuTTSMiniRepo is the release's Hub repo (gated: accept its terms on the
// model page once, then the token reads it).
const NeuTTSMiniRepo = "neuphonic/neutts-mini-1"

// The release's file names in the repo.
const (
	NeuTTSMiniBackboneFile = "neutts-backbone-q8_0.gguf"
	NeuTTSMiniDecoderFile  = "neutts-decoder-q8_0.gguf"
	NeuTTSMiniEncoderFile  = "neutts-voice-encoder-q8_0.gguf"
)

// The stock voices live in the release's code repository, not the model
// repo; they are fetched once from a pinned commit into
// ~/.cache/light/neutts/voices (or $LIGHT_NEUTTS_VOICES).
const (
	ntVoicesCommit = "508ae30ef672c0c523365d1671fbbd29851ada4d"
	ntVoicesURL    = "https://raw.githubusercontent.com/neuphonic/neutts/" + ntVoicesCommit + "/neutts/voices/"
)

// IsNeuTTSMiniRepo is true for the release's repo name or a folder holding
// its backbone.
func IsNeuTTSMiniRepo(repo string) bool {
	if strings.EqualFold(strings.TrimSuffix(repo, "/"), NeuTTSMiniRepo) {
		return true
	}
	if isLocalDir(repo) {
		_, err := os.Stat(filepath.Join(repo, NeuTTSMiniBackboneFile))
		return err == nil
	}
	return false
}

// LoadNeuTTSMiniRepo opens the backbone and decoder of a repo or folder.
func LoadNeuTTSMiniRepo(repo string) (*NeuTTSMiniTTS, error) {
	bb, err := repoFile(repo, NeuTTSMiniBackboneFile)
	if err != nil {
		return nil, ntGatedHint(repo, err)
	}
	dec, err := repoFile(repo, NeuTTSMiniDecoderFile)
	if err != nil {
		return nil, ntGatedHint(repo, err)
	}
	return LoadNeuTTSMiniTTS(bb, dec)
}

// LoadNeuTTSMiniRepoEncoder opens the voice encoder (cloning only).
func LoadNeuTTSMiniRepoEncoder(repo string) (*NeuTTSMiniEncoder, error) {
	p, err := repoFile(repo, NeuTTSMiniEncoderFile)
	if err != nil {
		return nil, ntGatedHint(repo, err)
	}
	return LoadNeuTTSMiniEncoder(p)
}

func ntGatedHint(repo string, err error) error {
	if isLocalDir(repo) {
		return err
	}
	return fmt.Errorf("%w (the repo is gated: accept its terms at https://huggingface.co/%s and set HF_TOKEN)", err, repo)
}

// NeuTTSMiniStockVoice is one of the release's voices.
type NeuTTSMiniStockVoice struct {
	Name, Language, Transcript string
}

func ntVoicesDir() string {
	if d := os.Getenv("LIGHT_NEUTTS_VOICES"); d != "" {
		return d
	}
	home, err := os.UserHomeDir()
	if err != nil {
		home = "."
	}
	return filepath.Join(home, ".cache", "light", "neutts", "voices", ntVoicesCommit[:12])
}

func ntVoiceFile(name string) (string, error) {
	dir := ntVoicesDir()
	p := filepath.Join(dir, name)
	if _, err := os.Stat(p); err == nil {
		return p, nil
	}
	if hub.Offline() {
		return "", fmt.Errorf("neutts: %s not cached in %s and offline mode is set", name, dir)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, ntVoicesURL+name, nil)
	if err != nil {
		return "", err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("neutts: download %s: %w", name, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("neutts: download %s: HTTP %d", name, resp.StatusCode)
	}
	tmp, err := os.CreateTemp(dir, name+".*.part")
	if err != nil {
		return "", err
	}
	_, err = io.Copy(tmp, resp.Body)
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(tmp.Name(), p)
	}
	if err != nil {
		os.Remove(tmp.Name())
		return "", fmt.Errorf("neutts: download %s: %w", name, err)
	}
	return p, nil
}

// NeuTTSMiniStockVoices lists the release's voices (fetching their index
// once).
func NeuTTSMiniStockVoices() ([]NeuTTSMiniStockVoice, error) {
	p, err := ntVoiceFile("voices.json")
	if err != nil {
		return nil, err
	}
	b, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	var m map[string]struct {
		Language   string `json:"language"`
		Transcript string `json:"transcript"`
	}
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("neutts: voices.json: %w", err)
	}
	var out []NeuTTSMiniStockVoice
	for k, v := range m {
		out = append(out, NeuTTSMiniStockVoice{k, v.Language, v.Transcript})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

// NeuTTSMiniStockVoiceFile is a stock voice's MTV file (fetched once).
func NeuTTSMiniStockVoiceFile(name string) (string, NeuTTSMiniStockVoice, error) {
	vs, err := NeuTTSMiniStockVoices()
	if err != nil {
		return "", NeuTTSMiniStockVoice{}, err
	}
	for _, v := range vs {
		if strings.EqualFold(v.Name, name) {
			p, err := ntVoiceFile(v.Name + ".mtv")
			return p, v, err
		}
	}
	var names []string
	for _, v := range vs {
		names = append(names, v.Name)
	}
	return "", NeuTTSMiniStockVoice{}, fmt.Errorf("neutts: no voice %q (voices: %s)", name, strings.Join(names, ", "))
}
