// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/devices"
	"github.com/tobias-nawa/tona/app/internal/qr"
)

// API compatibility handshake advertised by GET /api/devices/info so mobile and desktop clients
// can detect version skew and supported features cleanly (#710).
const (
	APIVersion   = 1
	MinClientAPI = 1
)

var apiCapabilities = []string{"sync_v1", "device_tokens_v1", "backup_v1"}

type authRequest struct {
	Token       string `json:"token"`
	DeviceToken string `json:"device_token,omitempty"`
	DeviceName  string `json:"device_name,omitempty"`
	Platform    string `json:"platform,omitempty"`
}

type deviceListItem struct {
	ID         string    `json:"id"`
	Name       string    `json:"name"`
	Platform   string    `json:"platform"`
	CreatedAt  time.Time `json:"created_at"`
	LastSeenAt time.Time `json:"last_seen_at"`
	Current    bool      `json:"current"`
}

func (s *api) deviceRoutes(r RouteRegistrar) {
	r.HandlePublic("POST /api/auth", s.loginAuth)
	r.HandlePublic("POST /api/pair/exchange", s.pairExchange)
	r.HandleScoped("GET /api/devices/info", s.devicesInfo)
	r.HandleDesktop("GET /api/devices", s.listDevices)
	r.HandleScoped("DELETE /api/devices/{id}", s.revokeDevice)
	r.HandleDesktop("POST /api/pair/create", s.createPair)
	r.HandleScoped("POST /api/sessions/revoke-all", s.revokeAllSessions)
	r.HandleDesktop("POST /api/sessions/revoke", s.revokeAllSessions)
}

func pickAuthToken(body authRequest) string {
	if body.Token != "" {
		return body.Token
	}
	return body.DeviceToken
}

func (s *api) loginSession(w http.ResponseWriter, r *http.Request) {
	s.handleAuth(w, r, false)
}

func (s *api) loginAuth(w http.ResponseWriter, r *http.Request) {
	s.handleAuth(w, r, true)
}

func (s *api) handleAuth(w http.ResponseWriter, r *http.Request, alwaysJSON bool) {
	var body authRequest
	if !readJSON(w, r, &body) {
		return
	}
	tok := pickAuthToken(body)
	if s.sessions.isMasterToken(tok) {
		if !s.sessions.issueSession(w, "") {
			writeError(w, http.StatusInternalServerError, "session_failed", "Could not start a session.")
			return
		}
		if alwaysJSON {
			writeJSON(w, http.StatusOK, authResponsePayload(nil))
			return
		}
		w.WriteHeader(http.StatusNoContent)
		return
	}
	if devices.IsDeviceToken(tok) {
		s.authDeviceToken(w, tok)
		return
	}
	name, platform := resolveDeviceIdentity(r, body)
	if res := s.sessions.redeemPair(w, tok, name, platform); res.redeemed {
		s.writePairRedeemResponse(w, res, alwaysJSON)
		return
	}
	writeError(w, http.StatusUnauthorized, "bad_token", "This link is not valid. Open the link that tona-app prints.")
}

func (s *api) pairExchange(w http.ResponseWriter, r *http.Request) {
	var body authRequest
	if !readJSON(w, r, &body) {
		return
	}
	tok := pickAuthToken(body)
	name, platform := resolveDeviceIdentity(r, body)
	res := s.sessions.redeemPair(w, tok, name, platform)
	if !res.redeemed {
		writeError(w, http.StatusUnauthorized, "bad_token", "This pairing code is invalid or expired.")
		return
	}
	s.writePairRedeemResponse(w, res, true)
}

func (s *api) authDeviceToken(w http.ResponseWriter, rawToken string) {
	devStore := s.sessions.deviceStore()
	if devStore == nil {
		writeError(w, http.StatusUnauthorized, "bad_token", "Paired device authentication is unavailable.")
		return
	}
	dev, ok, err := devStore.Authenticate(rawToken, true)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "device_error", "Could not verify device token.")
		return
	}
	if !ok {
		writeError(w, http.StatusUnauthorized, "bad_token", "This device has been revoked or is no longer recognized.")
		return
	}
	issued, active := s.sessions.issueDeviceSession(w, dev.ID)
	if !active {
		writeError(w, http.StatusUnauthorized, "bad_token", "This device has been revoked or is no longer recognized.")
		return
	}
	if !issued {
		writeError(w, http.StatusInternalServerError, "session_failed", "Could not start a session.")
		return
	}
	writeJSON(w, http.StatusOK, authResponsePayload(map[string]any{
		"device_id":   dev.ID,
		"device_name": dev.Name,
		"platform":    dev.Platform,
	}))
}

func authResponsePayload(extra map[string]any) map[string]any {
	out := map[string]any{
		"ok":             true,
		"api_version":    APIVersion,
		"min_client_api": MinClientAPI,
		"capabilities":   apiCapabilities,
	}
	for k, v := range extra {
		out[k] = v
	}
	return out
}

func (s *api) writePairRedeemResponse(w http.ResponseWriter, res pairRedeemResult, alwaysJSON bool) {
	if res.err != nil {
		if errors.Is(res.err, devices.ErrDeviceLimit) {
			writeError(w, http.StatusConflict, "device_limit", "Maximum paired devices reached. Remove an old device in Settings -> Devices first.")
			return
		}
		writeError(w, http.StatusInternalServerError, "device_error", "Could not save paired device.")
		return
	}
	if !res.sessionOK {
		writeError(w, http.StatusInternalServerError, "session_failed", "Could not start a session.")
		return
	}
	if res.unbound {
		if alwaysJSON {
			writeJSON(w, http.StatusOK, authResponsePayload(nil))
			return
		}
		w.WriteHeader(http.StatusNoContent)
		return
	}
	writeJSON(w, http.StatusOK, authResponsePayload(map[string]any{
		"device_id":    res.device.ID,
		"device_token": res.deviceToken,
		"device_name":  res.device.Name,
		"platform":     res.device.Platform,
	}))
}

func resolveDeviceIdentity(r *http.Request, body authRequest) (name, platform string) {
	if strings.TrimSpace(body.DeviceName) == "" && strings.TrimSpace(body.Platform) == "" {
		return devices.InferFromUserAgent(r.UserAgent())
	}
	platform = devices.NormalizePlatform(body.Platform)
	if strings.TrimSpace(body.Platform) == "" {
		_, platform = devices.InferFromUserAgent(r.UserAgent())
	}
	return devices.SanitizeName(body.DeviceName, platform), platform
}

func (s *api) baseURL() string {
	if s.cfg.BaseURL != "" {
		return strings.TrimRight(s.cfg.BaseURL, "/")
	}
	if s.cfg.PublicURL != "" {
		return strings.TrimRight(s.cfg.PublicURL, "/")
	}
	scheme := "http"
	if s.cfg.TLS {
		scheme = "https"
	}
	return scheme + "://127.0.0.1:" + s.cfg.Port
}

func (s *api) isHTTPS() bool {
	return s.cfg.TLS || strings.HasPrefix(strings.ToLower(s.cfg.PublicURL), "https://")
}

func (s *api) devicesInfo(w http.ResponseWriter, r *http.Request) {
	pairedCount := 0
	if devStore := s.sessions.deviceStore(); devStore != nil {
		if n, err := devStore.ActiveCount(); err == nil {
			pairedCount = n
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"lan_enabled":     s.cfg.LANEnabled,
		"https":           s.isHTTPS(),
		"base_url":        s.baseURL(),
		"public_url":      s.cfg.PublicURL,
		"active_sessions": s.sessions.count(),
		"paired_devices":  pairedCount,
		"paired_device":   isPairedDeviceRequest(r),
		"api_version":     APIVersion,
		"min_client_api":  MinClientAPI,
		"capabilities":    apiCapabilities,
	})
}

func (s *api) listDevices(w http.ResponseWriter, r *http.Request) {
	devStore := s.sessions.deviceStore()
	if devStore == nil {
		writeJSON(w, http.StatusOK, map[string]any{"devices": []deviceListItem{}})
		return
	}
	list, err := devStore.ListActive()
	if err != nil {
		writeError(w, http.StatusInternalServerError, "device_error", "Could not list paired devices.")
		return
	}
	curID := currentDeviceID(r.Context())
	items := make([]deviceListItem, 0, len(list))
	for _, d := range list {
		items = append(items, deviceListItem{
			ID:         d.ID,
			Name:       d.Name,
			Platform:   d.Platform,
			CreatedAt:  d.CreatedAt,
			LastSeenAt: d.LastSeenAt,
			Current:    curID != "" && d.ID == curID,
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"devices": items})
}

func (s *api) revokeDevice(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if !devices.IsValidID(id) {
		writeError(w, http.StatusBadRequest, "bad_request", "Invalid device ID.")
		return
	}
	if isPairedDeviceRequest(r) && id != currentDeviceID(r.Context()) {
		writeError(w, http.StatusForbidden, "desktop_only", "A paired device can only revoke itself.")
		return
	}
	if s.sessions.deviceStore() == nil {
		writeError(w, http.StatusServiceUnavailable, "unavailable", "Paired device storage is not available.")
		return
	}
	found, evicted, err := s.sessions.revokeDeviceWithStore(id)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "device_error", "Could not revoke paired device.")
		return
	}
	if !found {
		writeError(w, http.StatusNotFound, "not_found", "Paired device not found.")
		return
	}
	if currentDeviceID(r.Context()) == id {
		s.sessions.clearCookie(w)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":               true,
		"id":               id,
		"revoked_sessions": evicted,
	})
}

func (s *api) createPair(w http.ResponseWriter, r *http.Request) {
	var body struct{}
	if !readJSON(w, r, &body) {
		return
	}
	tok, exp, active, err := s.sessions.createPairToken(currentDeviceID(r.Context()))
	if err != nil {
		writeError(w, http.StatusInternalServerError, "pair_failed", "Could not create a pairing code.")
		return
	}
	if !active {
		writeError(w, http.StatusUnauthorized, "bad_token", "This device has been revoked or is no longer recognized.")
		return
	}
	// Fragment (#token=) never travels to servers, proxies, or Referer headers.
	pairURL := s.baseURL() + "/#token=" + tok
	code, err := qr.Encode(pairURL, qr.LevelM)
	if err != nil {
		code, err = qr.Encode(pairURL, qr.LevelL)
	}
	if err != nil {
		writeError(w, http.StatusInternalServerError, "qr_failed", "The pairing URL is too long to encode as a QR code.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"url":                pairURL,
		"expires_at":         exp.UTC().Format(time.RFC3339),
		"expires_in_seconds": int(pairTokenLife.Seconds()),
		"qr_size":            code.Size,
		"modules":            code.Modules,
	})
}

func (s *api) revokeAllSessions(w http.ResponseWriter, r *http.Request) {
	var body struct{}
	if !readJSON(w, r, &body) {
		return
	}
	revoked, revokedDevices, err := s.sessions.revokeAll(w)
	if err != nil {
		writeError(w, http.StatusInternalServerError, "device_error", "Could not revoke paired devices.")
		return
	}
	writeJSON(w, http.StatusOK, map[string]int{
		"revoked":         revoked,
		"revoked_devices": revokedDevices,
	})
}
