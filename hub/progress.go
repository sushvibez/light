package hub

import "sync/atomic"

// DefaultProgress, when set, makes every download that was not given its own
// Progress report through the callback it returns for (repo, filename). The
// CLI sets it so `light image` / `video` / `tts` show their downloads; a
// file already in the cache never calls it.
var defaultProgress atomic.Pointer[func(repo, filename string) Progress]

// SetDefaultProgress installs f as the default progress reporter (nil
// removes it).
func SetDefaultProgress(f func(repo, filename string) Progress) {
	if f == nil {
		defaultProgress.Store(nil)
		return
	}
	defaultProgress.Store(&f)
}

// progressFor returns p, or the default reporter's callback when p is nil.
func progressFor(p Progress, repo, filename string) Progress {
	if p != nil {
		return p
	}
	if f := defaultProgress.Load(); f != nil {
		return (*f)(repo, filename)
	}
	return nil
}
