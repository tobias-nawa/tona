// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore
import UIKit

public struct CanvasSheetView: View {
    public let isSidePane: Bool

    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var chatVM: ChatViewModel
    @Environment(\.colorScheme) private var scheme

    public init(isSidePane: Bool) {
        self.isSidePane = isSidePane
    }

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(appState.t("canvas.title"))
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(palette.ink)
                    let countText = chatVM.widgets.count == 1
                        ? appState.t("canvas.widgetOne")
                        : appState.tf("canvas.widgetMany", count: chatVM.widgets.count)
                    Text(countText)
                        .font(.system(size: 12.5))
                        .foregroundStyle(palette.muted)
                }
                Spacer()
                Button {
                    chatVM.isCanvasOpen = false
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(palette.inkSoft)
                        .frame(width: 44, height: 44)
                }
                .accessibilityLabel(appState.t("common.close"))
                .accessibilityIdentifier("canvas.closeButton")
            }
            .padding(.leading, 16)
            .padding(.trailing, 8)
            .padding(.top, isSidePane ? 4 : 10)

            ScrollView {
                if chatVM.widgets.isEmpty {
                    Text(appState.t("canvas.empty"))
                        .font(.system(size: 13.5))
                        .foregroundStyle(palette.muted)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 24)
                        .padding(.top, 48)
                } else {
                    LazyVStack(spacing: 12) {
                        ForEach(chatVM.widgets) { widget in
                            widgetCard(widget, palette: palette)
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 8)
                    .padding(.bottom, 28)
                }
            }
        }
        .background(palette.shell.ignoresSafeArea())
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("canvas.sheet")
    }

    @ViewBuilder
    private func widgetCard(_ widget: CanvasWidget, palette: TonaPalette) -> some View {
        switch widget.type {
        case "chart":
            ChartWidgetCard(widget: widget)
        case "calculator":
            CalculatorWidgetCard(widget: widget) { expr in
                Task { await chatVM.evaluateCalculator(widgetID: widget.id, expression: expr, isOnline: appState.isHostReachable) }
            } onCopy: { val in
                UIPasteboard.general.string = val
                appState.showToast("\(appState.t("common.copied")): \(val)")
            }
        case "keypoints":
            KeyPointsWidgetCard(widget: widget)
        default:
            GenericTextWidgetCard(widget: widget)
        }
    }
}

private struct ChartWidgetCard: View {
    let widget: CanvasWidget
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        let chart = widget.content.chart
        let categories = chart?.categories ?? []
        let values = chart?.series.first?.values ?? []
        let maxVal = max((values.max() ?? 1) * 1.15, 1.0)
        let isBar = chart?.spec.kind == "bar"

        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                Text(widget.title)
                    .font(.system(size: 14.5, weight: .semibold))
                    .foregroundStyle(palette.ink)
                Spacer()
                if let unit = chart?.spec.unit, !unit.isEmpty {
                    Text(unit)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(palette.muted)
                }
            }

            Canvas { context, size in
                drawChartGrid(context: &context, size: size, palette: palette)
                if isBar {
                    drawBars(context: &context, size: size, values: values, maxVal: maxVal, palette: palette)
                } else {
                    drawLine(context: &context, size: size, values: values, maxVal: maxVal, palette: palette)
                }
            }
            .frame(height: 112)

            if !categories.isEmpty {
                HStack(spacing: 4) {
                    ForEach(Array(categories.enumerated()), id: \.offset) { idx, label in
                        VStack(spacing: 2) {
                            if idx < values.count {
                                Text(formatPoint(values[idx]))
                                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                                    .foregroundStyle(palette.inkSoft)
                                    .lineLimit(1)
                            }
                            Text(label)
                                .font(.system(size: 11.5))
                                .foregroundStyle(palette.muted)
                                .lineLimit(1)
                        }
                        .frame(maxWidth: .infinity)
                    }
                }
            }
        }
        .padding(16)
        .background(palette.sheet)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
        .shadow(color: Color.black.opacity(scheme == .dark ? 0.3 : 0.05), radius: 2, y: 1)
    }

    private func drawChartGrid(context: inout GraphicsContext, size: CGSize, palette: TonaPalette) {
        let topY: CGFloat = 10
        let bottomY = size.height - 8
        let midY = topY + (bottomY - topY) * 0.5
        for (y, color) in [(topY, palette.line), (midY, palette.line), (bottomY, palette.lineStrong)] {
            var path = Path()
            path.move(to: CGPoint(x: 0, y: y))
            path.addLine(to: CGPoint(x: size.width, y: y))
            context.stroke(path, with: .color(color), lineWidth: 1)
        }
    }

    private func drawBars(
        context: inout GraphicsContext,
        size: CGSize,
        values: [Double],
        maxVal: Double,
        palette: TonaPalette
    ) {
        guard !values.isEmpty else { return }
        let topY: CGFloat = 10
        let bottomY = size.height - 8
        let innerH = bottomY - topY
        let slot = size.width / CGFloat(values.count)
        let barW = min(48, slot * 0.5)
        for (idx, val) in values.enumerated() {
            let h = max(6, CGFloat(val / maxVal) * innerH)
            let x = CGFloat(idx) * slot + (slot - barW) / 2
            let rect = CGRect(x: x, y: bottomY - h, width: barW, height: h)
            let color = idx == values.count - 1 ? palette.chart0 : palette.chart1
            context.fill(Path(roundedRect: rect, cornerRadius: TonaRadius.xs), with: .color(color))
        }
    }

    private func drawLine(
        context: inout GraphicsContext,
        size: CGSize,
        values: [Double],
        maxVal: Double,
        palette: TonaPalette
    ) {
        guard !values.isEmpty else { return }
        let topY: CGFloat = 10
        let bottomY = size.height - 8
        let innerH = bottomY - topY
        let span = max(1, values.count - 1)
        let points: [CGPoint] = values.enumerated().map { idx, val in
            let x = 14 + CGFloat(idx) * ((size.width - 28) / CGFloat(span))
            let y = bottomY - CGFloat(val / maxVal) * innerH
            return CGPoint(x: x, y: y)
        }
        var linePath = Path()
        for (idx, pt) in points.enumerated() {
            if idx == 0 { linePath.move(to: pt) } else { linePath.addLine(to: pt) }
        }
        var areaPath = linePath
        if let last = points.last, let first = points.first {
            areaPath.addLine(to: CGPoint(x: last.x, y: bottomY))
            areaPath.addLine(to: CGPoint(x: first.x, y: bottomY))
            areaPath.closeSubpath()
        }
        context.fill(areaPath, with: .color(palette.chart0.opacity(0.12)))
        context.stroke(linePath, with: .color(palette.chart0), style: StrokeStyle(lineWidth: 2.2, lineCap: .round, lineJoin: .round))
        for pt in points {
            let dot = CGRect(x: pt.x - 3.8, y: pt.y - 3.8, width: 7.6, height: 7.6)
            context.fill(Path(ellipseIn: dot), with: .color(palette.sheet))
            context.stroke(Path(ellipseIn: dot), with: .color(palette.chart0), lineWidth: 2)
        }
    }

    private func formatPoint(_ value: Double) -> String {
        value.truncatingRemainder(dividingBy: 1) == 0 ? String(format: "%.0f", value) : String(format: "%.2f", value)
    }
}

private struct CalculatorWidgetCard: View {
    let widget: CanvasWidget
    let onCommit: (String) -> Void
    let onCopy: (String) -> Void

    @EnvironmentObject private var appState: AppState
    @Environment(\.colorScheme) private var scheme
    @State private var expr: String = ""

    var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        let activeExpr = expr.isEmpty ? (widget.content.expression ?? "") : expr
        let liveResult = FormulaEvaluator.evaluate(activeExpr) ?? widget.content.result ?? "-"

        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(widget.title)
                    .font(.system(size: 14.5, weight: .semibold))
                    .foregroundStyle(palette.ink)
                Spacer()
                Button(appState.t("common.copy")) {
                    onCopy(liveResult)
                }
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(palette.inkSoft)
            }

            HStack {
                TextField(appState.t("canvas.calcPlaceholder"), text: $expr)
                    .font(.system(size: 16, design: .monospaced))
                    .foregroundStyle(palette.ink)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .onSubmit { onCommit(expr) }
            }
            .padding(.horizontal, 10)
            .frame(height: 42)
            .background(palette.surface)
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))

            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text("=")
                    .font(.system(size: 18, design: .monospaced))
                    .foregroundStyle(palette.neutralCue)
                Text(liveResult)
                    .font(.system(size: 20, weight: .semibold, design: .monospaced))
                    .foregroundStyle(palette.ink)
            }

            if let history = widget.content.history, !history.isEmpty {
                Divider().overlay(palette.lineSubtle)
                VStack(spacing: 4) {
                    ForEach(history) { row in
                        Button {
                            expr = row.expression
                        } label: {
                            HStack {
                                Text(row.expression)
                                    .font(.system(size: 12.5, design: .monospaced))
                                    .foregroundStyle(palette.muted)
                                Spacer()
                                Text("= \(row.result)")
                                    .font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(palette.inkSoft)
                            }
                            .frame(minHeight: 32)
                        }
                        .buttonStyle(.plain)
                    }
                }
            }
        }
        .padding(16)
        .background(palette.sheet)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
        .shadow(color: Color.black.opacity(scheme == .dark ? 0.3 : 0.05), radius: 2, y: 1)
        .onAppear {
            if expr.isEmpty {
                expr = widget.content.expression ?? ""
            }
        }
    }
}

private struct KeyPointsWidgetCard: View {
    let widget: CanvasWidget
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                Text(widget.title)
                    .font(.system(size: 14.5, weight: .semibold))
                    .foregroundStyle(palette.ink)
                Spacer()
                if let caption = widget.content.caption, !caption.isEmpty {
                    Text(caption)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(palette.muted)
                }
            }

            VStack(spacing: 0) {
                ForEach(widget.content.points ?? []) { pt in
                    HStack(alignment: .firstTextBaseline, spacing: 12) {
                        if let label = pt.label, let val = pt.value {
                            Text(label)
                                .font(.system(size: 13.5))
                                .foregroundStyle(palette.muted)
                            Spacer()
                            Text(val)
                                .font(.system(size: 13.5, weight: .medium))
                                .foregroundStyle(palette.ink)
                                .multilineTextAlignment(.trailing)
                        } else {
                            Text(pt.text)
                                .font(.system(size: 13.5))
                                .foregroundStyle(palette.inkBody)
                            Spacer()
                        }
                    }
                    .padding(.vertical, 8)
                    Divider().overlay(palette.lineSubtle)
                }
            }
        }
        .padding(16)
        .background(palette.sheet)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
        .shadow(color: Color.black.opacity(scheme == .dark ? 0.3 : 0.05), radius: 2, y: 1)
    }
}

private struct GenericTextWidgetCard: View {
    let widget: CanvasWidget
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 10) {
            Text(widget.title)
                .font(.system(size: 14.5, weight: .semibold))
                .foregroundStyle(palette.ink)
            if let text = widget.content.text, !text.isEmpty {
                Text(text)
                    .font(.system(size: 14))
                    .foregroundStyle(palette.inkBody)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .background(palette.sheet)
        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.md, style: .continuous))
        .shadow(color: Color.black.opacity(scheme == .dark ? 0.3 : 0.05), radius: 2, y: 1)
    }
}
