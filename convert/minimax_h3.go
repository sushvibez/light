package convert

import (
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/hub"
)

// MiniMaxAI/MiniMax-H3-Image ships the files of MiniMax-H3's text encoder
// (14 equal files, 66.7 GB), so one download, or one converted folder,
// serves both.
const (
	h3Repo      = "MiniMaxAI/MiniMax-H3"
	h3ImageRepo = "MiniMaxAI/MiniMax-H3-Image"
)

// TextEncoderRepo is the repo whose text encoder repo's is a copy of: the
// one a converted folder names as its source. It is repo itself for all but
// MiniMax-H3-Image.
func TextEncoderRepo(repo string) string {
	if strings.EqualFold(strings.Trim(repo, "/"), h3ImageRepo) {
		return h3Repo
	}
	return repo
}

// TextEncoderSource is the repo to fetch repo's text encoder from: of the
// two that have MiniMax-H3's, the one with more of it in the cache.
func TextEncoderSource(repo string) string {
	canon := TextEncoderRepo(repo)
	if canon == h3Repo && hub.CachedBytes(h3ImageRepo, TextEncoder) > hub.CachedBytes(h3Repo, TextEncoder) {
		return h3ImageRepo
	}
	return canon
}

// diffusersSuffix: MiniMax-H3-Image's plain folders hold the original
// layout, <component>_diffusers the one read here.
const diffusersSuffix = "_diffusers"

// componentDir is a component's folder in a local pipeline folder.
func componentDir(repo, component string) string {
	if d := filepath.Join(repo, component+diffusersSuffix); isDir(d) {
		return d
	}
	return filepath.Join(repo, ComponentFolder(repo, component))
}
