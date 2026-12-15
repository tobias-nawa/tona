// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

import SwiftUI
import TonaCore

public struct ChatsDrawerView: View {
    @EnvironmentObject private var appState: AppState
    @EnvironmentObject private var chatVM: ChatViewModel
    @Environment(\.colorScheme) private var scheme

    public init() {}

    public var body: some View {
        let palette = TonaPalette.forScheme(scheme)
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Color.black.opacity(0.38)
                    .ignoresSafeArea()
                    .onTapGesture { chatVM.isDrawerOpen = false }

                VStack(alignment: .leading, spacing: 0) {
                    HStack {
                        Text(appState.t("chat.title"))
                            .font(TonaFont.title3())
                            .foregroundStyle(palette.ink)
                        Spacer()
                        Button {
                            chatVM.isDrawerOpen = false
                        } label: {
                            Image(systemName: "xmark")
                                .font(TonaFont.callout(weight: .medium))
                                .foregroundStyle(palette.inkSoft)
                                .frame(width: 44, height: 44)
                        }
                        .accessibilityLabel(appState.t("common.close"))
                    }
                    .padding(.leading, 16)
                    .padding(.trailing, 8)
                    .frame(height: 48)

                    HStack(spacing: 8) {
                        Image(systemName: "magnifyingglass")
                            .font(TonaFont.subheadline())
                            .foregroundStyle(palette.muted)
                        TextField(appState.t("chat.searchPlaceholder"), text: $chatVM.drawerSearch)
                            .font(TonaFont.callout())
                            .foregroundStyle(palette.ink)
                    }
                    .padding(.horizontal, 12)
                    .frame(minHeight: 40)
                    .background(palette.surface)
                    .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                    .padding(.horizontal, 12)
                    .padding(.bottom, 10)

                    Button {
                        chatVM.startNewChat()
                        appState.showToast(appState.t("chat.newChatToast"))
                    } label: {
                        HStack(spacing: 10) {
                            Image(systemName: "plus")
                                .font(TonaFont.subheadline(weight: .semibold))
                                .foregroundStyle(palette.accent)
                            Text(appState.t("chat.newChat"))
                                .font(TonaFont.subheadline(weight: .medium))
                                .foregroundStyle(palette.ink)
                            Spacer()
                        }
                        .padding(.horizontal, 12)
                        .frame(height: 44)
                        .background(palette.subpane)
                        .overlay(
                            RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous)
                                .stroke(palette.line, lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
                    }
                    .buttonStyle(.plain)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 8)
                    .accessibilityIdentifier("chat.newChatButton")

                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 2) {
                            let calendar = Calendar.current
                            let todayChats = chatVM.filteredChats.filter { calendar.isDateInToday($0.updated) }
                            let earlierChats = chatVM.filteredChats.filter { !calendar.isDateInToday($0.updated) }

                            if !todayChats.isEmpty {
                                groupHeader(appState.t("chat.today"), palette: palette)
                                ForEach(todayChats) { item in
                                    threadRow(item, palette: palette)
                                }
                            }
                            if !earlierChats.isEmpty {
                                groupHeader(appState.t("chat.earlier"), palette: palette)
                                ForEach(earlierChats) { item in
                                    threadRow(item, palette: palette)
                                }
                            }
                            if todayChats.isEmpty && earlierChats.isEmpty {
                                Text(appState.t("notes.noMatches"))
                                    .font(TonaFont.footnote())
                                    .foregroundStyle(palette.muted)
                                    .frame(maxWidth: .infinity)
                                    .padding(.top, 24)
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.bottom, 24)
                    }
                }
                .frame(width: min(322, geo.size.width * 0.82))
                .background(palette.sheet)
                .overlay(alignment: .trailing) {
                    Rectangle().fill(palette.line).frame(width: 1)
                }
                .shadow(color: Color.black.opacity(0.18), radius: 24, x: 4)
            }
        }
    }

    private func groupHeader(_ title: String, palette: TonaPalette) -> some View {
        Text(title)
            .font(TonaFont.caption(weight: .semibold))
            .foregroundStyle(palette.muted)
            .padding(.horizontal, 8)
            .padding(.top, 10)
            .padding(.bottom, 4)
    }

    private func threadRow(_ item: ChatMeta, palette: TonaPalette) -> some View {
        let isActive = chatVM.activeChat?.id == item.id
        let displayTitle = item.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? appState.t("chat.newChat")
            : item.title
        return Button {
            Task { await chatVM.selectChat(id: item.id, isOnline: appState.isHostReachable || appState.isDemoMode) }
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(displayTitle)
                    .font(TonaFont.subheadline(weight: isActive ? .semibold : .medium))
                    .foregroundStyle(isActive ? palette.accent : palette.ink)
                    .lineLimit(1)
                Text(item.updated.formatted(date: .abbreviated, time: .shortened))
                    .font(TonaFont.caption())
                    .foregroundStyle(palette.muted)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 9)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(isActive ? palette.activeSoft : Color.clear)
            .clipShape(RoundedRectangle(cornerRadius: TonaRadius.sm, style: .continuous))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("chat.thread.\(item.id)")
    }
}
