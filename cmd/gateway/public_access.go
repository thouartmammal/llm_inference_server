package main

import (
	"fmt"
	"mime"
	"net/http"
	"os"
	"strconv"
	"sync"
	"time"
)

type publicAccess struct {
	mu     sync.Mutex
	active int
	recent []time.Time
}

func publicAccessFromEnv() (*publicAccess, error) {
	raw := os.Getenv("GATEWAY_PUBLIC_ACCESS")
	if raw == "" {
		return nil, nil
	}
	enabled, err := strconv.ParseBool(raw)
	if err != nil {
		return nil, fmt.Errorf("GATEWAY_PUBLIC_ACCESS must be true or false")
	}
	if !enabled {
		return nil, nil
	}
	return &publicAccess{}, nil
}

func (p *publicAccess) protect(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/generate" && r.Method == http.MethodPost {
			contentType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
			if err != nil || contentType != "application/json" {
				http.Error(w, "Content-Type must be application/json", http.StatusUnsupportedMediaType)
				return
			}
			if !p.admit(time.Now()) {
				w.Header().Set("Retry-After", "60")
				http.Error(w, "generation request limit reached", http.StatusTooManyRequests)
				return
			}
			defer p.release()
		}
		next.ServeHTTP(w, r)
	})
}

func (p *publicAccess) admit(now time.Time) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	cutoff := now.Add(-time.Minute)
	first := 0
	for first < len(p.recent) && !p.recent[first].After(cutoff) {
		first++
	}
	p.recent = p.recent[first:]
	if p.active >= 4 || len(p.recent) >= 10 {
		return false
	}
	p.active++
	p.recent = append(p.recent, now)
	return true
}

func (p *publicAccess) release() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.active--
}
