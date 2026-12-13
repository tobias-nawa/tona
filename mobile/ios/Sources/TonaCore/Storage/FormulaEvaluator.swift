// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import Foundation

public enum FormulaEvaluator {
    public static let maxExpressionLength = 512
    public static let maxDepth = 32

    public static func evaluate(_ raw: String) -> String? {
        let normalized = raw
            .replacingOccurrences(of: ",", with: ".")
            .replacingOccurrences(of: "\u{00D7}", with: "*")
            .replacingOccurrences(of: "\u{00F7}", with: "/")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalized.isEmpty, normalized.count <= maxExpressionLength else { return nil }
        guard let tokens = tokenize(normalized), !tokens.isEmpty else { return nil }

        var parser = Parser(tokens: tokens)
        guard let value = parser.parseExpression(),
              parser.isAtEnd,
              value.isFinite else {
            return nil
        }
        return formatResult(value)
    }

    private enum Token: Equatable {
        case number(Double)
        case op(Character)
        case leftParen
        case rightParen
    }

    private static func tokenize(_ input: String) -> [Token]? {
        var tokens: [Token] = []
        let chars = Array(input)
        var index = 0

        while index < chars.count {
            let ch = chars[index]
            if ch.isWhitespace {
                index += 1
                continue
            }
            if ch.isNumber || ch == "." {
                let start = index
                var hasDot = false
                while index < chars.count && (chars[index].isNumber || chars[index] == ".") {
                    if chars[index] == "." {
                        if hasDot { return nil }
                        hasDot = true
                    }
                    index += 1
                }
                guard let number = Double(String(chars[start..<index])) else { return nil }
                tokens.append(.number(number))
                continue
            }
            switch ch {
            case "+", "-", "*", "/":
                tokens.append(.op(ch))
            case "(":
                tokens.append(.leftParen)
            case ")":
                tokens.append(.rightParen)
            default:
                return nil
            }
            index += 1
        }
        return tokens
    }

    private struct Parser {
        let tokens: [Token]
        var index: Int = 0
        var depth: Int = 0

        var isAtEnd: Bool { index >= tokens.count }

        mutating func enter() -> Bool {
            depth += 1
            return depth <= FormulaEvaluator.maxDepth
        }

        mutating func leave() {
            depth -= 1
        }

        mutating func parseExpression() -> Double? {
            guard var left = parseTerm() else { return nil }
            while !isAtEnd, case let .op(op) = tokens[index], op == "+" || op == "-" {
                index += 1
                guard let right = parseTerm() else { return nil }
                left = (op == "+") ? (left + right) : (left - right)
            }
            return left
        }

        mutating func parseTerm() -> Double? {
            guard var left = parseFactor() else { return nil }
            while !isAtEnd, case let .op(op) = tokens[index], op == "*" || op == "/" {
                index += 1
                guard let right = parseFactor() else { return nil }
                if op == "/" && right == 0 { return nil }
                left = (op == "*") ? (left * right) : (left / right)
            }
            return left
        }

        mutating func parseFactor() -> Double? {
            guard !isAtEnd else { return nil }
            switch tokens[index] {
            case .op("-"):
                guard enter() else { return nil }
                defer { leave() }
                index += 1
                guard let val = parseFactor() else { return nil }
                return -val
            case .op("+"):
                guard enter() else { return nil }
                defer { leave() }
                index += 1
                return parseFactor()
            case .leftParen:
                guard enter() else { return nil }
                defer { leave() }
                index += 1
                guard let val = parseExpression(), !isAtEnd, tokens[index] == .rightParen else {
                    return nil
                }
                index += 1
                return val
            case let .number(val):
                index += 1
                return val
            default:
                return nil
            }
        }
    }

    private static func formatResult(_ value: Double) -> String? {
        guard value.isFinite else { return nil }
        if value == 0 { return "0" }
        let rounded: Double
        if abs(value) >= 1e15 {
            rounded = value.rounded()
        } else {
            let scaled = value * 10_000
            guard scaled.isFinite else { return nil }
            rounded = scaled.rounded() / 10_000
        }
        guard rounded.isFinite else { return nil }
        if rounded == 0 { return "0" }
        var formatted = abs(rounded) >= 1e15
            ? String(format: "%.15g", rounded)
            : String(format: "%.4f", rounded)
        if !formatted.contains("e") && !formatted.contains("E") {
            while formatted.contains(".") && (formatted.hasSuffix("0") || formatted.hasSuffix(".")) {
                formatted.removeLast()
            }
        }
        let lowered = formatted.lowercased()
        guard !lowered.contains("inf"), !lowered.contains("nan") else { return nil }
        return formatted
    }
}
