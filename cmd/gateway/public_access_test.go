package main

import (
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"
)

func TestPublicAccessConfiguration(t *testing.T) {
	t.Setenv("GATEWAY_PUBLIC_ACCESS", "")
	if access, err := publicAccessFromEnv(); err != nil || access != nil {
		t.Fatalf("private mode: access = %v, error = %v", access, err)
	}
	t.Setenv("GATEWAY_PUBLIC_ACCESS", "true")
	if access, err := publicAccessFromEnv(); err != nil || access == nil {
		t.Fatalf("public mode: access = %v, error = %v", access, err)
	}
	t.Setenv("GATEWAY_PUBLIC_ACCESS", "invalid")
	if _, err := publicAccessFromEnv(); err == nil {
		t.Fatal("invalid public mode was accepted")
	}
}

func TestPublicAccessAllowsRequestsAndLimitsStreaming(t *testing.T) {
	t.Setenv("GATEWAY_PUBLIC_ACCESS", "true")
	access, err := publicAccessFromEnv()
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	handler := access.protect(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		flusher, ok := w.(http.Flusher)
		if !ok {
			t.Error("streaming flusher is unavailable")
			return
		}
		_, _ = w.Write([]byte("event\n"))
		flusher.Flush()
	}))
	request := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, request)
	if rec.Code != http.StatusOK || calls != 1 {
		t.Fatalf("unauthenticated request: status = %d, calls = %d", rec.Code, calls)
	}

	request = httptest.NewRequest(http.MethodPost, "/generate", nil)
	request.Header.Set("Content-Type", "text/plain")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, request)
	if rec.Code != http.StatusUnsupportedMediaType || calls != 1 {
		t.Fatalf("non-JSON request: status = %d, calls = %d", rec.Code, calls)
	}

	request.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, request)
	if rec.Code != http.StatusOK || !rec.Flushed || calls != 2 {
		t.Fatalf("unauthenticated stream: status = %d, flushed = %t, calls = %d", rec.Code, rec.Flushed, calls)
	}
	for i := 1; i < 10; i++ {
		handler.ServeHTTP(httptest.NewRecorder(), request)
	}
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, request)
	if rec.Code != http.StatusTooManyRequests || calls != 11 {
		t.Fatalf("rate-limited request: status = %d, calls = %d", rec.Code, calls)
	}
}

func TestPublicAccessLimitsAndRelease(t *testing.T) {
	access := &publicAccess{}
	start := time.Unix(1000, 0)
	for i := 0; i < 4; i++ {
		if !access.admit(start) {
			t.Fatalf("request %d was rejected", i)
		}
	}
	if access.admit(start) {
		t.Fatal("accepted a fifth concurrent request")
	}
	for i := 0; i < 4; i++ {
		access.release()
	}
	for i := 0; i < 6; i++ {
		if !access.admit(start) {
			t.Fatalf("request %d was rejected before the rate limit", i+5)
		}
		access.release()
	}
	if access.admit(start.Add(59 * time.Second)) {
		t.Fatal("accepted more than 10 requests in a minute")
	}
	if !access.admit(start.Add(time.Minute)) {
		t.Fatal("rejected a request after the rate window expired")
	}
	access.release()
}

func TestPublicAccessRejectsExcessConcurrentRequests(t *testing.T) {
	t.Setenv("GATEWAY_PUBLIC_ACCESS", "true")
	access, err := publicAccessFromEnv()
	if err != nil {
		t.Fatal(err)
	}
	started := make(chan struct{}, 4)
	release := make(chan struct{})
	handler := access.protect(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		started <- struct{}{}
		<-release
	}))
	request := httptest.NewRequest(http.MethodPost, "/generate", nil)
	request.Header.Set("Content-Type", "application/json")
	var requests sync.WaitGroup
	for i := 0; i < 4; i++ {
		requests.Add(1)
		go func() {
			defer requests.Done()
			handler.ServeHTTP(httptest.NewRecorder(), request.Clone(request.Context()))
		}()
	}
	for i := 0; i < 4; i++ {
		<-started
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, request)
	close(release)
	requests.Wait()
	if rec.Code != http.StatusTooManyRequests {
		t.Fatalf("fifth concurrent request: status = %d, want 429", rec.Code)
	}
}
