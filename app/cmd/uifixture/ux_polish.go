// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package main

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
)

const pythonForecastReply = "Here is a short Python snippet for Open-Meteo:\n\n```python\n" +
	"import json\n" +
	"from urllib.request import urlopen\n\n" +
	"def fetch_forecast(lat=52.52, lon=13.41):\n" +
	"    # 5-day daily highs and lows (Celsius)\n" +
	"    base = \"https://api.open-meteo.com/v1/forecast\"\n" +
	"    q = f\"?latitude={lat}&longitude={lon}&forecast_days=5\"\n" +
	"    with urlopen(base + q, timeout=10) as resp:\n" +
	"        return json.load(resp)[\"daily\"]\n" +
	"```\n"

func handleUXPolishChat(w http.ResponseWriter, r *http.Request) bool {
	if r.URL.Path != "/v1/chat/completions" {
		return false
	}
	raw, _ := io.ReadAll(io.LimitReader(r.Body, 256<<10))
	r.Body = io.NopCloser(strings.NewReader(string(raw)))
	var req struct {
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if json.Unmarshal(raw, &req) != nil || len(req.Messages) == 0 {
		return false
	}
	last := req.Messages[len(req.Messages)-1]
	if last.Role == "tool" {
		return handleUXPolishToolTurn(w, req.Messages, last.Content)
	}
	low := strings.ToLower(last.Content)
	if strings.Contains(low, "open-meteo") && strings.Contains(low, "python") {
		writeTextSSE(w, pythonForecastReply)
		return true
	}
	if strings.Contains(low, "plot highs and lows") {
		args, _ := json.Marshal(map[string]any{
			"title":      "5-Day Forecast (Berlin)",
			"kind":       "line",
			"unit":       "°C",
			"categories": []string{"Mon", "Tue", "Wed", "Thu", "Fri"},
			"series": []map[string]any{
				{"name": "High", "values": []float64{17, 19, 21, 18, 16}},
				{"name": "Low", "values": []float64{9, 10, 12, 11, 8}},
			},
		})
		writeToolCallSSE(w, "call_ux_chart", "create_chart", string(args))
		return true
	}
	return false
}

func handleUXPolishToolTurn(w http.ResponseWriter, msgs []struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}, toolText string) bool {
	if strings.Contains(toolText, "Source: inline data") && strings.Contains(toolText, "High") {
		args, _ := json.Marshal(map[string]any{
			"title": "Key points",
			"points": []map[string]any{
				{"text": "Warmest day is Wednesday at 21 °C high / 12 °C low."},
				{"text": "Cooler finish on Friday (16 °C high, 8 °C low)."},
				{"text": "Average daily spread stays steady at 8 to 9 °C."},
			},
		})
		writeToolCallSSE(w, "call_ux_kp", "add_keypoints_widget", string(args))
		return true
	}
	if strings.HasPrefix(toolText, "Added widget ") {
		for _, m := range msgs {
			if m.Role == "user" && strings.Contains(strings.ToLower(m.Content), "plot highs and lows") {
				writeTextSSE(w, "Temperatures peak midweek at **21 °C** on Wednesday before easing to **16 °C** on Friday. I added the 5-day line chart and key points to your canvas.")
				return true
			}
		}
	}
	return false
}
