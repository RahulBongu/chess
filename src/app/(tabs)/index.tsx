import { router } from 'expo-router';
import { useState } from 'react';
import {
  Alert,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { ChessBoard } from '@/components/ChessBoard';
import { ChessGame, type ChessSquare, type PromotionPiece } from '@/chess';
import { ChessColors, PIECE_GLYPHS, PIECE_NAMES } from '@/theme/chess';
import { ScreenChrome, Spacing } from '@/constants/theme';

const PROMOTION_OPTIONS: PromotionPiece[] = ['q', 'r', 'b', 'n'];

export default function ChessScreen() {
  const { width } = useWindowDimensions();
  const [game] = useState(() => new ChessGame());
  const [, setRevision] = useState(0);
  const [selectedSquare, setSelectedSquare] = useState<ChessSquare | null>(null);
  const [legalDestinations, setLegalDestinations] = useState<ChessSquare[]>([]);
  const [pendingPromotion, setPendingPromotion] = useState<{ from: ChessSquare; to: ChessSquare } | null>(null);

  const bump = () => setRevision((value) => value + 1);
  const boardSize = Math.min(width - 24, 420);

  const resetSelection = () => {
    setSelectedSquare(null);
    setLegalDestinations([]);
  };

  const handleSquarePress = (square: ChessSquare) => {
    if (pendingPromotion) {
      return;
    }

    if (selectedSquare && legalDestinations.includes(square)) {
      if (game.isPromotionMove(selectedSquare, square)) {
        setPendingPromotion({ from: selectedSquare, to: square });
        return;
      }

      const move = game.tryMove({ from: selectedSquare, to: square });
      if (move) {
        resetSelection();
        bump();
      }
      return;
    }

    const piece = game.pieceAt(square);
    if (piece && piece.color === game.turn()) {
      setSelectedSquare(square);
      setLegalDestinations(game.legalDestinations(square));
    } else {
      resetSelection();
    }
  };

  const handleUndo = () => {
    if (game.undo()) {
      resetSelection();
      bump();
    }
  };

  const handleRestart = () => {
    game.reset();
    resetSelection();
    bump();
  };

  const handleOpenLiveGame = () => {
    try {
      router.push('/live-game');
    } catch (error) {
      Alert.alert(
        'Navigation failed',
        error instanceof Error ? error.message : 'Unable to open Live Game.',
      );
    }
  };

  const handlePromotion = (piece: PromotionPiece) => {
    if (!pendingPromotion) {
      return;
    }
    const move = game.tryMove({ from: pendingPromotion.from, to: pendingPromotion.to, promotion: piece });
    if (move) {
      resetSelection();
      bump();
    }
    setPendingPromotion(null);
  };

  const turnLabel = game.turn() === 'w' ? 'White' : 'Black';
  const statusLabel = game.isCheckmate()
    ? `Checkmate — ${game.turn() === 'w' ? 'Black' : 'White'} wins`
    : game.isStalemate()
      ? 'Stalemate'
      : game.isDraw()
        ? 'Draw'
        : game.isCheck()
          ? `${turnLabel} is in check`
          : `${turnLabel} to move`;

  const history = game.history();

  return (
    <SafeAreaView style={styles.safeArea}>
      <ScrollView contentContainerStyle={styles.content} showsVerticalScrollIndicator={false}>
        <View style={styles.header}>
          <Text style={styles.title} accessibilityRole="header">
            AI Chess Navigator
          </Text>
          <Text style={styles.subtitle}>Local chessboard — on-device analysis is available in Board Study</Text>
        </View>

        <View style={styles.statusCard}>
          <Text style={styles.statusText} accessibilityLiveRegion="polite">
            {statusLabel}
          </Text>
          <Text style={styles.statusMeta} accessibilityLiveRegion="polite">
            Move {Math.ceil(game.moveCount() / 2) || 1} · {history.length} plies
          </Text>
        </View>

        <View style={styles.boardWrapper}>
          <ChessBoard
            game={game}
            selectedSquare={selectedSquare}
            legalDestinations={legalDestinations}
            onSquarePress={handleSquarePress}
            boardSize={boardSize}
          />
        </View>

        <View style={styles.controls}>
          <Pressable
            style={styles.button}
            onPress={handleUndo}
            accessibilityRole="button"
            accessibilityLabel="Undo last move"
            accessibilityState={{ disabled: history.length === 0 }}
            hitSlop={8}>
            <Text style={styles.buttonText}>Undo</Text>
          </Pressable>
          <Pressable
            style={[styles.button, styles.secondaryButton]}
            onPress={handleRestart}
            accessibilityRole="button"
            accessibilityLabel="Restart game"
            accessibilityHint="Reset the board to the starting position"
            hitSlop={8}>
            <Text style={styles.buttonText}>Restart</Text>
          </Pressable>
          <Pressable
            style={[styles.button, styles.setupButton]}
            onPress={() => router.push('/camera-setup')}
            accessibilityRole="button"
            accessibilityLabel="Open camera and board setup"
            hitSlop={8}>
            <Text style={styles.buttonText}>Camera / Board Setup</Text>
          </Pressable>
          <Pressable
            style={[styles.button, styles.liveButton]}
            onPress={handleOpenLiveGame}
            accessibilityRole="button"
            accessibilityLabel="Open live game"
            hitSlop={8}>
            <Text style={styles.buttonText}>Live Game</Text>
          </Pressable>
          <Pressable
            style={[styles.button, styles.setupButton]}
            onPress={() => router.push('/study')}
            accessibilityRole="button"
            accessibilityLabel="Open board study"
            hitSlop={8}>
            <Text style={styles.buttonText}>Board Study</Text>
          </Pressable>
          {typeof __DEV__ !== 'undefined' && __DEV__ ? (
            <Pressable
              style={[styles.button, styles.setupButton]}
              onPress={() => router.push('/camera-lab')}
              accessibilityRole="button"
              accessibilityLabel="Open camera lab diagnostics"
              hitSlop={8}>
              <Text style={styles.buttonText}>Camera Lab</Text>
            </Pressable>
          ) : null}
        </View>

        <View style={styles.card}>
          <Text style={styles.cardTitle}>Move history</Text>
          {history.length === 0 ? (
            <Text style={styles.emptyText}>No moves yet.</Text>
          ) : (
            <View style={styles.historyList}>
              {history.map((san, index) => (
                <Text key={`${san}-${index}`} style={styles.historyItem}>
                  {Math.floor(index / 2) + 1}
                  {index % 2 === 0 ? '.' : '...'} {san}
                </Text>
              ))}
            </View>
          )}
        </View>

        <View style={styles.card}>
          <Text style={styles.cardTitle}>Analysis</Text>
          <Text style={styles.cardBody}>
            Board Study includes on-device Chal 2.0.0 analysis with an explicit heuristic fallback. This main board remains a manual play area.
          </Text>
        </View>
      </ScrollView>

      <Modal
        visible={Boolean(pendingPromotion)}
        transparent
        animationType="fade"
        accessibilityViewIsModal>
        <View style={styles.modalBackdrop}>
          <View style={styles.modalCard}>
            <Text style={styles.modalTitle} accessibilityRole="header">
            Promote pawn
          </Text>
            <View style={styles.promotionRow}>
              {PROMOTION_OPTIONS.map((piece) => (
                <Pressable
                  key={piece}
                  style={styles.promotionButton}
                  onPress={() => handlePromotion(piece)}
                  accessibilityRole="button"
                  accessibilityLabel={`Promote to ${PIECE_NAMES[piece]}`}
                  hitSlop={8}>
                  <Text
                    style={styles.promotionGlyph}
                    accessibilityElementsHidden
                    importantForAccessibility="no-hide-descendants">
                    {PIECE_GLYPHS[`w${piece}`]}
                  </Text>
                </Pressable>
              ))}
            </View>
            <Pressable
              style={styles.cancelButton}
              onPress={() => setPendingPromotion(null)}
              accessibilityRole="button"
              accessibilityLabel="Cancel promotion"
              hitSlop={8}>
              <Text style={styles.cancelText}>Cancel</Text>
            </Pressable>
          </View>
        </View>
      </Modal>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
  },
  content: {
    padding: Spacing.two,
    gap: Spacing.two,
    alignItems: 'center',
  },
  header: {
    width: '100%',
    alignItems: 'center',
    gap: Spacing.one,
  },
  title: {
    fontSize: 24,
    fontWeight: '700',
  },
  subtitle: {
    fontSize: 13,
    opacity: 0.7,
    textAlign: 'center',
  },
  statusCard: {
    width: '100%',
    padding: Spacing.two,
    borderRadius: 12,
    backgroundColor: ScreenChrome.surfaceTint,
    alignItems: 'center',
    gap: Spacing.half,
  },
  statusText: {
    fontSize: 16,
    fontWeight: '600',
  },
  statusMeta: {
    fontSize: 12,
    opacity: 0.7,
  },
  boardWrapper: {
    width: '100%',
    alignItems: 'center',
  },
  controls: {
    width: '100%',
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: Spacing.two,
    justifyContent: 'center',
  },
  button: {
    paddingHorizontal: Spacing.three,
    paddingVertical: Spacing.two,
    borderRadius: 10,
    backgroundColor: ScreenChrome.primary,
  },
  secondaryButton: {
    backgroundColor: ScreenChrome.secondary,
  },
  setupButton: {
    backgroundColor: '#7B5EA7',
  },
  liveButton: {
    backgroundColor: '#1B8A5A',
  },
  buttonText: {
    color: ScreenChrome.onPrimary,
    fontWeight: '600',
    fontSize: 14,
  },
  card: {
    width: '100%',
    padding: Spacing.two,
    borderRadius: 12,
    backgroundColor: ScreenChrome.surfaceMuted,
    gap: Spacing.two,
  },
  cardTitle: {
    fontSize: 16,
    fontWeight: '700',
  },
  cardBody: {
    fontSize: 13,
    opacity: 0.8,
  },
  emptyText: {
    fontSize: 13,
    opacity: 0.6,
  },
  historyList: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: Spacing.two,
  },
  historyItem: {
    fontSize: 13,
    fontFamily: 'monospace',
  },
  modalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(0,0,0,0.45)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  modalCard: {
    width: '80%',
    padding: Spacing.three,
    borderRadius: 16,
    backgroundColor: ScreenChrome.onPrimary,
    alignItems: 'center',
    gap: Spacing.two,
  },
  modalTitle: {
    fontSize: 18,
    fontWeight: '700',
  },
  promotionRow: {
    flexDirection: 'row',
    gap: Spacing.two,
  },
  promotionButton: {
    width: 56,
    height: 56,
    borderRadius: 12,
    backgroundColor: ScreenChrome.surfaceTint,
    alignItems: 'center',
    justifyContent: 'center',
  },
  promotionGlyph: {
    fontSize: 34,
    color: ChessColors.blackPiece,
  },
  cancelButton: {
    paddingHorizontal: Spacing.three,
    paddingVertical: Spacing.two,
  },
  cancelText: {
    color: ScreenChrome.primary,
    fontWeight: '600',
  },
});