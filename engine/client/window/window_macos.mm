// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// macOS native WebView window: Cocoa NSWindow hosting a WKWebView with standard Edit/Window menus.
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>

#include <string>
#include <string_view>

#include "client/window/window.h"

@interface TonaWindowDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate>
@property(nonatomic, weak) NSWindow* window;
@end

namespace {

void stop_app_loop() {
    NSApplication* app = [NSApplication sharedApplication];
    [app stop:nil];
    // Post a dummy event so -[NSApplication run] wakes up and returns to C++ immediately.
    NSEvent* wakeup = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                         location:NSZeroPoint
                                    modifierFlags:0
                                        timestamp:0
                                     windowNumber:0
                                          context:nil
                                          subtype:0
                                            data1:0
                                            data2:0];
    if (wakeup != nil) [app postEvent:wakeup atStart:YES];
}

bool is_http_or_https(NSURL* url) {
    NSString* scheme = url.scheme.lowercaseString;
    return [scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"];
}

bool is_internal_webview_url(NSURL* url) {
    if (url == nil || url.absoluteString == nil) return false;
    const std::string_view sv(url.absoluteString.UTF8String);
    return sv == "about:blank" || tona::client::window::is_allowed_loopback_url(sv);
}

NSMenuItem* make_edit_menu_item() {
    NSMenuItem* editItem = [[NSMenuItem alloc] init];
    NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [editMenu addItemWithTitle:@"Redo" action:@selector(redo:) keyEquivalent:@"Z"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    [editItem setSubmenu:editMenu];
    return editItem;
}

NSMenu* build_main_menu(NSString* title) {
    NSMenu* mainMenu = [[NSMenu alloc] init];

    NSMenuItem* appItem = [[NSMenuItem alloc] init];
    NSMenu* appMenu = [[NSMenu alloc] init];
    NSString* quitTitle = [NSString stringWithFormat:@"Quit %@", title];
    [appMenu addItemWithTitle:quitTitle action:@selector(terminate:) keyEquivalent:@"q"];
    [appItem setSubmenu:appMenu];
    [mainMenu addItem:appItem];

    [mainMenu addItem:make_edit_menu_item()];

    NSMenuItem* winItem = [[NSMenuItem alloc] init];
    NSMenu* winMenu = [[NSMenu alloc] initWithTitle:@"Window"];
    [winMenu addItemWithTitle:@"Close" action:@selector(performClose:) keyEquivalent:@"w"];
    [winItem setSubmenu:winMenu];
    [mainMenu addItem:winItem];
    return mainMenu;
}

}  // namespace

@implementation TonaWindowDelegate

- (void)windowWillClose:(NSNotification*)notification {
    (void)notification;
    stop_app_loop();
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication*)sender {
    (void)sender;
    // Stop the run loop instead of exiting the process so `tona app` can shut down `tona-app` cleanly.
    if (self.window != nil) [self.window orderOut:nil];
    stop_app_loop();
    return NSTerminateCancel;
}

- (void)webView:(WKWebView*)webView
    decidePolicyForNavigationAction:(WKNavigationAction*)navigationAction
                    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    (void)webView;
    NSURL* url = navigationAction.request.URL;
    if (is_internal_webview_url(url)) {
        decisionHandler(WKNavigationActionPolicyAllow);
        return;
    }
    if (is_http_or_https(url)) [[NSWorkspace sharedWorkspace] openURL:url];
    decisionHandler(WKNavigationActionPolicyCancel);
}

- (WKWebView*)webView:(WKWebView*)webView
    createWebViewWithConfiguration:(WKWebViewConfiguration*)configuration
               forNavigationAction:(WKNavigationAction*)navigationAction
                    windowFeatures:(WKWindowFeatures*)windowFeatures {
    (void)webView;
    (void)configuration;
    (void)windowFeatures;
    NSURL* url = navigationAction.request.URL;
    if (url != nil && is_http_or_https(url)) [[NSWorkspace sharedWorkspace] openURL:url];
    return nil;
}

@end

namespace tona::client::window {

Result open_native(const Spec& spec, std::string& reason) {
    reason.clear();
    if (!is_allowed_loopback_url(spec.url)) {
        reason = "URL is not an allowed loopback address";
        return Result::Failed;
    }
    if (!can_open_native(current_display_env())) {
        reason = "native window disabled by TONA_APP_NO_WINDOW";
        return Result::Unavailable;
    }
    const Spec s = clamp_spec(spec);
    @autoreleasepool {
        NSString* title = [NSString stringWithUTF8String:s.title.c_str()];
        NSURL* url = [NSURL URLWithString:[NSString stringWithUTF8String:s.url.c_str()]];
        if (url == nil) {
            reason = "invalid URL for NSURL";
            return Result::Failed;
        }
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        [app setMainMenu:build_main_menu(title)];

        const NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                        NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        NSRect frame = NSMakeRect(0, 0, s.width, s.height);
        NSWindow* win = [[NSWindow alloc] initWithContentRect:frame
                                                    styleMask:style
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        [win setTitle:title];
        [win setMinSize:NSMakeSize(s.min_width, s.min_height)];
        [win setAppearance:[NSAppearance appearanceNamed:NSAppearanceNameAqua]];
        [win center];

        WKWebViewConfiguration* config = [[WKWebViewConfiguration alloc] init];
        WKWebView* view = [[WKWebView alloc] initWithFrame:win.contentView.bounds configuration:config];
        view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

        TonaWindowDelegate* delegate = [[TonaWindowDelegate alloc] init];
        delegate.window = win;
        app.delegate = delegate;
        win.delegate = delegate;
        view.navigationDelegate = delegate;
        view.UIDelegate = delegate;

        [win setContentView:view];
        [view loadRequest:[NSURLRequest requestWithURL:url]];
        [win makeKeyAndOrderFront:nil];
        if (@available(macOS 14.0, *)) {
            [app activate];
        }
        [app run];
        app.delegate = nil;
    }
    return Result::Closed;
}

}  // namespace tona::client::window
