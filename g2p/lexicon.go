package g2p

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/sushvibez/light/hub"
)

// misaki's American English dictionaries (Apache-2.0), fetched once from
// the misaki repository at a pinned commit and cached under
// ~/.cache/light/misaki (or $LIGHT_MISAKI_DIR).
const (
	misakiCommit = "e820629b96334db28227df37f280e4836d46fadb"
	misakiURL    = "https://raw.githubusercontent.com/hexgrad/misaki/" + misakiCommit + "/misaki/data/"
)

// LexiconDir is where the dictionaries are cached.
func LexiconDir() string {
	if d := os.Getenv("LIGHT_MISAKI_DIR"); d != "" {
		return d
	}
	home, err := os.UserHomeDir()
	if err != nil {
		home = "."
	}
	return filepath.Join(home, ".cache", "light", "misaki", misakiCommit[:12])
}

// lexiconFile returns the local path of one dictionary, downloading it
// when missing (not when HF_HUB_OFFLINE is set).
func lexiconFile(name string) (string, error) {
	dir := LexiconDir()
	p := filepath.Join(dir, name)
	if _, err := os.Stat(p); err == nil {
		return p, nil
	}
	if hub.Offline() {
		return "", fmt.Errorf("g2p: %s not cached in %s and offline mode is set", name, dir)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, misakiURL+name, nil)
	if err != nil {
		return "", err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("g2p: download %s: %w", name, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("g2p: download %s: HTTP %d", name, resp.StatusCode)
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
		return "", fmt.Errorf("g2p: download %s: %w", name, err)
	}
	return p, nil
}

// entry is one dictionary value: a phoneme string, or phoneme strings by
// part-of-speech tag (a nil value is Python's None).
type entry struct {
	ps   string
	tags map[string]*string
}

func (e *entry) UnmarshalJSON(b []byte) error {
	if len(b) > 0 && b[0] == '"' {
		return json.Unmarshal(b, &e.ps)
	}
	return json.Unmarshal(b, &e.tags)
}

func loadDict(path string) (map[string]entry, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var d map[string]entry
	if err := json.Unmarshal(raw, &d); err != nil {
		return nil, fmt.Errorf("g2p: %s: %w", filepath.Base(path), err)
	}
	return growDictionary(d), nil
}

// capitalize is Python's str.capitalize: first character upper, the rest
// lower.
func capitalize(s string) string {
	r, n := utf8.DecodeRuneInString(s)
	if n == 0 {
		return s
	}
	return string(unicode.ToUpper(r)) + strings.ToLower(s[n:])
}

// growDictionary adds the capitalized form of lowercase keys and the
// lowercase form of capitalized ones (misaki's Lexicon.grow_dictionary).
func growDictionary(d map[string]entry) map[string]entry {
	e := make(map[string]entry, len(d)*2)
	for k, v := range d {
		if utf8.RuneCountInString(k) < 2 {
			continue
		}
		if k == strings.ToLower(k) {
			if c := capitalize(k); c != k {
				e[c] = v
			}
		} else if k == capitalize(strings.ToLower(k)) {
			e[strings.ToLower(k)] = v
		}
	}
	for k, v := range d {
		e[k] = v
	}
	return e
}
