/**
 * Below are the colors that are used in the app. The colors are defined in the light and dark mode.
 * There are many other ways to style your app. For example, [Nativewind](https://www.nativewind.dev/), [Tamagui](https://tamagui.dev/), [unistyles](https://reactnativeunistyles.vercel.app), etc.
 */

import '@/global.css';

import { Platform } from 'react-native';

export const Colors = {
  light: {
    text: '#000000',
    background: '#ffffff',
    backgroundElement: '#F0F0F3',
    backgroundSelected: '#E0E1E6',
    textSecondary: '#60646C',
  },
  dark: {
    text: '#ffffff',
    background: '#000000',
    backgroundElement: '#212225',
    backgroundSelected: '#2E3135',
    textSecondary: '#B0B4BA',
  },
} as const;

export type ThemeColor = keyof typeof Colors.light & keyof typeof Colors.dark;

/**
 * Shared screen chrome colors used by the utility screens (Camera Lab and
 * Board Study). Values are intentionally theme-agnostic: these screens
 * render on the default background in both light and dark mode.
 */
export const ScreenChrome = {
  primary: '#208AEF',
  secondary: '#6C757D',
  disabled: '#B0BEC5',
  onPrimary: '#FFFFFF',
  error: '#B00020',
  previewBackground: '#000000',
  surfaceMuted: '#F4F4F6',
  surfaceTint: '#EAF1F8',
  overlayCyan: '#00E5FF',
} as const;

export type ScreenChromeColor = keyof typeof ScreenChrome;

/**
 * Shared button chrome for the utility screens. Screens spread these
 * objects and override only what differs (minimum width, colors), so the
 * padding/radius/alignment contract lives in one place.
 */
export const ChromeButton = {
  base: {
    paddingHorizontal: 16,
    paddingVertical: 8,
    borderRadius: 10,
    alignItems: 'center' as const,
  },
  primary: { backgroundColor: ScreenChrome.primary },
  secondary: { backgroundColor: ScreenChrome.secondary },
  disabled: { backgroundColor: ScreenChrome.disabled },
  text: { color: ScreenChrome.onPrimary, fontWeight: '600' as const, fontSize: 14 },
} as const;

export const Fonts = Platform.select({
  ios: {
    /** iOS `UIFontDescriptorSystemDesignDefault` */
    sans: 'system-ui',
    /** iOS `UIFontDescriptorSystemDesignSerif` */
    serif: 'ui-serif',
    /** iOS `UIFontDescriptorSystemDesignRounded` */
    rounded: 'ui-rounded',
    /** iOS `UIFontDescriptorSystemDesignMonospaced` */
    mono: 'ui-monospace',
  },
  default: {
    sans: 'normal',
    serif: 'serif',
    rounded: 'normal',
    mono: 'monospace',
  },
  web: {
    sans: 'var(--font-display)',
    serif: 'var(--font-serif)',
    rounded: 'var(--font-rounded)',
    mono: 'var(--font-mono)',
  },
});

export const Spacing = {
  half: 2,
  one: 4,
  two: 8,
  three: 16,
  four: 24,
  five: 32,
  six: 64,
  seven: 128,
} as const;

export const BottomTabInset = Platform.select({ ios: 50, android: 80 }) ?? 0;
export const MaxContentWidth = 800;
