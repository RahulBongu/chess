import { router } from 'expo-router';
import { Platform, Pressable, ScrollView, StyleSheet, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { ThemedText } from '@/components/themed-text';
import { ThemedView } from '@/components/themed-view';
import { Collapsible } from '@/components/ui/collapsible';
import { BottomTabInset, MaxContentWidth, Spacing } from '@/constants/theme';
import { THIRD_PARTY_NOTICES } from '@/constants/third-party-notices';
import { useTheme } from '@/hooks/use-theme';

export default function HelpScreen() {
  const safeAreaInsets = useSafeAreaInsets();
  const insets = {
    ...safeAreaInsets,
    bottom: safeAreaInsets.bottom + BottomTabInset + Spacing.three,
  };
  const theme = useTheme();

  const contentPlatformStyle = Platform.select({
    android: {
      paddingTop: insets.top,
      paddingLeft: insets.left,
      paddingRight: insets.right,
      paddingBottom: insets.bottom,
    },
    web: {
      paddingTop: Spacing.six,
      paddingBottom: Spacing.four,
    },
  });

  return (
    <ScrollView
      style={[styles.scrollView, { backgroundColor: theme.background }]}
      contentInset={insets}
      contentContainerStyle={[styles.contentContainer, contentPlatformStyle]}>
      <ThemedView style={styles.container}>
        <ThemedView style={styles.titleContainer}>
          <ThemedText type="subtitle" accessibilityRole="header">
            Help &amp; About
          </ThemedText>
          <ThemedText style={styles.centerText} themeColor="textSecondary">
            AI Chess Navigator helps you play, set up, track, and analyse a
            physical chessboard entirely on your device.
          </ThemedText>
        </ThemedView>

        <ThemedView style={styles.sectionsWrapper}>
          <Collapsible title="Getting started">
            <ThemedText type="small">
              Use the board tab for a local game, Camera / Board Setup to
              calibrate the board corners, Live Game to track a physical
              board, and Board Study to import a FEN or PGN for offline
              analysis.
            </ThemedText>
            <View style={styles.actions}>
              <Pressable
                style={({ pressed }) => [styles.actionButton, pressed && styles.pressed]}
                onPress={() => router.push('/camera-setup')}
                accessibilityRole="button"
                accessibilityLabel="Open camera and board setup"
                hitSlop={8}>
                <ThemedText type="link">Camera / Board Setup</ThemedText>
              </Pressable>
              <Pressable
                style={({ pressed }) => [styles.actionButton, pressed && styles.pressed]}
                onPress={() => router.push('/board-review')}
                accessibilityRole="button"
                accessibilityLabel="Open manual position review"
                hitSlop={8}>
                <ThemedText type="link">Manual Position Review</ThemedText>
              </Pressable>
              <Pressable
                style={({ pressed }) => [styles.actionButton, pressed && styles.pressed]}
                onPress={() => router.push('/study')}
                accessibilityRole="button"
                accessibilityLabel="Open Board Study"
                hitSlop={8}>
                <ThemedText type="link">Board Study</ThemedText>
              </Pressable>
            </View>
          </Collapsible>

          <Collapsible title="Camera and calibration tips">
            <ThemedText type="small">
              Keep the whole playing area visible, avoid glare and deep
              shadows, and tap the four playing-area corners in clockwise
              order: top-left, top-right, bottom-right, then bottom-left.
              Hold the phone steady while the position is being verified.
            </ThemedText>
          </Collapsible>

          <Collapsible title="Live recognition accuracy">
            <ThemedText type="small">
              Live recognition is deliberately conservative: when square
              evidence is uncertain, it asks you to review or recalibrate
              instead of guessing. Automatic start and the first move are
              still being validated on real devices, so use manual position
              review whenever the guidance does not verify.
            </ThemedText>
          </Collapsible>

          <Collapsible title="Privacy">
            <ThemedText type="small">
              Camera frames and chess analysis stay on this device. The app
              has no accounts, advertising, analytics, cloud sync, or remote
              storage. Temporary calibration captures are kept only while you
              review them and are deleted after retake, confirmation, or
              leaving the setup flow.
            </ThemedText>
          </Collapsible>

          <Collapsible title="Engine">
            <ThemedText type="small">
              Board Study uses the embedded Chal 2.0.0 engine on Android.
              When that native engine is unavailable, the app falls back to a
              disclosed 2-ply heuristic engine. No network access is used for
              analysis.
            </ThemedText>
          </Collapsible>

          <Collapsible title="Third-party licences">
            <ThemedText type="small">{THIRD_PARTY_NOTICES}</ThemedText>
          </Collapsible>
        </ThemedView>
      </ThemedView>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  scrollView: {
    flex: 1,
  },
  contentContainer: {
    flexDirection: 'row',
    justifyContent: 'center',
  },
  container: {
    maxWidth: MaxContentWidth,
    flexGrow: 1,
  },
  titleContainer: {
    gap: Spacing.three,
    alignItems: 'center',
    paddingHorizontal: Spacing.four,
    paddingVertical: Spacing.six,
  },
  centerText: {
    textAlign: 'center',
  },
  sectionsWrapper: {
    gap: Spacing.five,
    paddingHorizontal: Spacing.four,
    paddingTop: Spacing.three,
  },
  actions: {
    gap: Spacing.two,
    marginTop: Spacing.three,
  },
  actionButton: {
    alignSelf: 'flex-start',
    paddingVertical: Spacing.two,
    paddingHorizontal: Spacing.three,
    borderRadius: Spacing.three,
  },
  pressed: {
    opacity: 0.7,
  },
});
