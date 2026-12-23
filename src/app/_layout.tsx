import { DarkTheme, DefaultTheme, ThemeProvider, Stack } from 'expo-router';
import * as SplashScreen from 'expo-splash-screen';
import { Pressable, StyleSheet, Text, View, useColorScheme } from 'react-native';

import { AnimatedSplashOverlay } from '@/components/animated-icon';
import { Colors, Spacing } from '@/constants/theme';

SplashScreen.preventAutoHideAsync();

export function ErrorBoundary({ retry }: { error: Error; retry: () => Promise<void> }) {
  const colorScheme = useColorScheme();
  const colors = Colors[colorScheme === 'dark' ? 'dark' : 'light'];

  return (
    <View
      style={[styles.errorContainer, { backgroundColor: colors.background }]}
      accessibilityLiveRegion="polite">
      <Text
        style={[styles.errorTitle, { color: colors.text }]}
        accessibilityRole="header">
        Something went wrong
      </Text>
      <Text style={[styles.errorMessage, { color: colors.textSecondary }]}>
        The current screen could not be displayed. Nothing was uploaded; please
        try again.
      </Text>
      <Pressable
        accessibilityRole="button"
        accessibilityLabel="Retry the current screen"
        hitSlop={12}
        onPress={() => void retry()}
        style={({ pressed }) => [
          styles.retryButton,
          { backgroundColor: colors.backgroundElement, opacity: pressed ? 0.7 : 1 },
        ]}>
        <Text style={[styles.retryLabel, { color: colors.text }]}>Try again</Text>
      </Pressable>
    </View>
  );
}

export default function RootLayout() {
  const colorScheme = useColorScheme();
  return (
    <ThemeProvider value={colorScheme === 'dark' ? DarkTheme : DefaultTheme}>
      <AnimatedSplashOverlay />
      <Stack screenOptions={{ headerShown: false }}>
        <Stack.Screen name="(tabs)" options={{ headerShown: false }} />
        <Stack.Screen name="board-review" options={{ headerShown: false }} />
      </Stack>
    </ThemeProvider>
  );
}

const styles = StyleSheet.create({
  errorContainer: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: Spacing.four,
    gap: Spacing.three,
  },
  errorTitle: {
    fontSize: 22,
    fontWeight: '700',
    textAlign: 'center',
  },
  errorMessage: {
    fontSize: 16,
    lineHeight: 22,
    textAlign: 'center',
  },
  retryButton: {
    minHeight: Spacing.four + Spacing.four,
    minWidth: Spacing.six * 2 + Spacing.three,
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 12,
    paddingHorizontal: Spacing.four,
    paddingVertical: Spacing.two,
  },
  retryLabel: {
    fontSize: 16,
    fontWeight: '600',
  },
});
