import { useLocalSearchParams } from 'expo-router';
import { useEffect, useRef, useState } from 'react';
import {
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
  useWindowDimensions,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { ChessBoard } from '@/components/ChessBoard';
import { ChessGame } from '@/chess';
import type { EngineAnalysisResult } from '@/chess/engine';
import { createDefaultEngine, type EngineSelection } from '@/chess/engineSelection';
import { importStudyInput, type StudyPosition } from '@/study/studyGame';
import { handleStudyRouteFen, type StudyRouteState } from '@/study/studyRouteHandler';
import { ScreenChrome, Spacing } from '@/constants/theme';

function formatEvaluation(result: EngineAnalysisResult): string {
  if (result.terminal === 'checkmate') {
    return 'Checkmate';
  }
  if (result.terminal === 'stalemate') {
    return 'Stalemate';
  }
  if (result.terminal === 'draw') {
    return 'Draw';
  }
  if (result.mate !== null && result.mate !== undefined) {
    return result.mate > 0
      ? `Mate in ${result.mate}`
      : `Mated in ${Math.abs(result.mate)}`;
  }
  return `${result.score} centipawns`;
}

export default function StudyScreen() {
  const { width } = useWindowDimensions();
  const { fen: routeFen } = useLocalSearchParams<{ fen?: string }>();
  const [input, setInput] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [positions, setPositions] = useState<StudyPosition[]>([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [moves, setMoves] = useState<string[]>([]);
  const lastImportedFenRef = useRef<string | null>(null);
  const routeStateRef = useRef<StudyRouteState>({
    input: '',
    positions: [],
    moves: [],
    currentIndex: 0,
    error: null,
    lastImportedFen: null,
  });

  // Keep a ref mirror so the route-import effect below can run only when the
  // route FEN changes, without capturing stale React state in its closure.
  useEffect(() => {
    routeStateRef.current = {
      input,
      positions,
      moves,
      currentIndex,
      error,
      lastImportedFen: lastImportedFenRef.current,
    };
  });

  useEffect(() => {
    if (!routeFen || typeof routeFen !== 'string') {
      return;
    }
    const currentRouteState = routeStateRef.current;
    const { state: nextState, updated } = handleStudyRouteFen(currentRouteState, routeFen);
    if (updated) {
      lastImportedFenRef.current = nextState.lastImportedFen;
      setInput(nextState.input);
      setError(nextState.error);
      setPositions(nextState.positions);
      setMoves(nextState.moves);
      setCurrentIndex(nextState.currentIndex);
    } else if (nextState.error && nextState.error !== currentRouteState.error) {
      setError(nextState.error);
    }
  }, [routeFen]);

  const [engineSelection] = useState<EngineSelection>(() => createDefaultEngine());
  const analysisTokenRef = useRef(0);
  const [analysis, setAnalysis] = useState<EngineAnalysisResult | null>(null);
  const [analysisFen, setAnalysisFen] = useState<string | null>(null);
  const [analyzingFen, setAnalyzingFen] = useState<string | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [analysisErrorFen, setAnalysisErrorFen] = useState<string | null>(null);

  const boardSize = Math.min(width - 24, 420);

  const handleImport = () => {
    const result = importStudyInput(input);
    if (!result) {
      setError('Invalid FEN or PGN. Check the text and try again.');
      setPositions([]);
      setMoves([]);
      setCurrentIndex(0);
      return;
    }

    setError(null);
    setPositions(result.positions);
    setMoves(result.moves);
    setCurrentIndex(0);
  };

  const handleClear = () => {
    setInput('');
    setError(null);
    setPositions([]);
    setMoves([]);
    setCurrentIndex(0);
  };

  const handleAnalyze = async () => {
    if (!current) {
      return;
    }

    const token = ++analysisTokenRef.current;
    const requestedFen = current.fen;
    setAnalyzingFen(requestedFen);
    setAnalysisError(null);
    setAnalysisErrorFen(null);

    try {
      const result = await engineSelection.engine.analyze(requestedFen);
      if (token !== analysisTokenRef.current) {
        return;
      }
      setAnalysis(result);
      setAnalysisFen(result.fen ?? requestedFen);
    } catch (error) {
      if (token !== analysisTokenRef.current) {
        return;
      }
      setAnalysisError(error instanceof Error ? error.message : 'Analysis failed.');
      setAnalysisErrorFen(requestedFen);
    } finally {
      if (token === analysisTokenRef.current) {
        setAnalyzingFen(null);
      }
    }
  };

  const current = positions[currentIndex];
  const game = current ? new ChessGame(current.fen) : null;
  const displayedAnalysis =
    current && analysisFen === current.fen ? analysis : null;
  const displayedAnalysisError =
    current && analysisErrorFen === current.fen ? analysisError : null;
  const isAnalyzing = Boolean(current && analyzingFen === current.fen);

  useEffect(() => {
    analysisTokenRef.current += 1;
    engineSelection.engine.stop();
  }, [currentIndex, positions, engineSelection]);

  useEffect(() => {
    return () => {
      engineSelection.engine.stop();
    };
  }, [engineSelection]);

  const canGoBack = currentIndex > 0;
  const canGoForward = currentIndex < positions.length - 1;

  return (
    <SafeAreaView style={styles.safeArea}>
      <ScrollView contentContainerStyle={styles.content} showsVerticalScrollIndicator={false}>
        <Text style={styles.title} accessibilityRole="header">
          Board Study
        </Text>
        <Text style={styles.body}>
          Paste a FEN position or PGN game. Everything is parsed locally and offline.
        </Text>

        <View style={styles.engineCard}>
          <Text style={styles.engineName}>
            {engineSelection.engineName === 'chal-2.0.0'
              ? 'Engine: Chal 2.0.0 (embedded NNUE)'
              : 'Engine: Heuristic v1 (2-ply)'}
          </Text>
          {engineSelection.fallbackReason ? (
            <Text style={styles.fallbackText}>{engineSelection.fallbackReason}</Text>
          ) : (
            <Text style={styles.engineDetail}>
              Runs in-process on this device. No network access is used.
            </Text>
          )}
        </View>

        <TextInput
          style={styles.input}
          value={input}
          onChangeText={setInput}
          placeholder="Paste FEN or PGN here"
          multiline
          autoCapitalize="none"
          autoCorrect={false}
          accessibilityLabel="FEN or PGN input"
          accessibilityHint="Paste a chess position or game, then choose Import"
        />

        <View style={styles.controls}>
          <Pressable
            style={styles.primaryButton}
            onPress={handleImport}
            accessibilityRole="button"
            accessibilityLabel="Import FEN or PGN"
            hitSlop={8}>
            <Text style={styles.buttonText}>Import</Text>
          </Pressable>
          <Pressable
            style={styles.secondaryButton}
            onPress={handleClear}
            accessibilityRole="button"
            accessibilityLabel="Clear imported position"
            hitSlop={8}>
            <Text style={styles.buttonText}>Clear</Text>
          </Pressable>
        </View>

        {error ? (
          <Text style={styles.error} accessibilityLiveRegion="polite">
            {error}
          </Text>
        ) : null}

        {game ? (
          <View style={styles.controls}>
            <Pressable
              style={isAnalyzing ? styles.disabledButton : styles.primaryButton}
              onPress={handleAnalyze}
              disabled={isAnalyzing}
              accessibilityRole="button"
              accessibilityLabel={isAnalyzing ? 'Analyzing position' : 'Analyze current position'}
              accessibilityState={{ disabled: isAnalyzing, busy: isAnalyzing }}
              hitSlop={8}>
              <Text style={styles.buttonText}>{isAnalyzing ? 'Analyzing...' : 'Analyze'}</Text>
            </Pressable>
          </View>
        ) : null}

        {displayedAnalysis ? (
          <View style={styles.card}>
            <Text style={styles.cardTitle}>
              {displayedAnalysis.engine === 'chal-2.0.0'
                ? 'Chal 2.0.0 suggestion'
                : 'Heuristic fallback suggestion'}
            </Text>
            <Text style={styles.body} accessibilityLiveRegion="polite">
              {displayedAnalysis.bestMove
                ? `Suggested move: ${displayedAnalysis.bestMove.san} (${displayedAnalysis.bestMove.from} to ${displayedAnalysis.bestMove.to})`
                : 'No legal move available.'}
            </Text>
            <Text style={styles.body}>
              Evaluation: {formatEvaluation(displayedAnalysis)} ({displayedAnalysis.perspective}) · depth {displayedAnalysis.depth} · positions evaluated {displayedAnalysis.positionsEvaluated ?? displayedAnalysis.nodes}
            </Text>
            {displayedAnalysis.pv.length > 0 ? (
              <Text style={styles.body}>Predicted line: {displayedAnalysis.pv.join(' ')}</Text>
            ) : null}
            {displayedAnalysis.terminal !== 'none' ? (
              <Text style={styles.body}>Terminal: {displayedAnalysis.terminal}</Text>
            ) : null}
            <Text style={styles.body}>
              {displayedAnalysis.engine === 'chal-2.0.0'
                ? 'Computed on-device by Chal 2.0.0 with embedded NNUE. No network access is used.'
                : 'Heuristic fallback: evaluates one reply per side and is not grandmaster-strength analysis.'}
            </Text>
          </View>
        ) : null}

        {displayedAnalysisError ? (
          <Text style={styles.error} accessibilityLiveRegion="polite">
            {displayedAnalysisError}
          </Text>
        ) : null}

        {game ? (
          <>
            <View style={styles.boardWrapper}>
              <ChessBoard
                game={game}
                selectedSquare={null}
                legalDestinations={[]}
                onSquarePress={() => {}}
                boardSize={boardSize}
                interactive={false}
              />
            </View>

            <Text style={styles.status} accessibilityLiveRegion="polite">
              Position {currentIndex + 1} of {positions.length}
              {current?.moveSan ? ` — ${current.moveSan}` : ''}
            </Text>

            <View style={styles.controls}>
              <Pressable
                style={canGoBack ? styles.secondaryButton : styles.disabledButton}
                onPress={() => canGoBack && setCurrentIndex(0)}
                disabled={!canGoBack}
                accessibilityRole="button"
                accessibilityLabel="Go to first position"
                accessibilityState={{ disabled: !canGoBack }}
                hitSlop={8}>
                <Text style={styles.buttonText}>First</Text>
              </Pressable>
              <Pressable
                style={canGoBack ? styles.secondaryButton : styles.disabledButton}
                onPress={() => canGoBack && setCurrentIndex((value) => value - 1)}
                disabled={!canGoBack}
                accessibilityRole="button"
                accessibilityLabel="Go to previous position"
                accessibilityState={{ disabled: !canGoBack }}
                hitSlop={8}>
                <Text style={styles.buttonText}>Prev</Text>
              </Pressable>
              <Pressable
                style={canGoForward ? styles.secondaryButton : styles.disabledButton}
                onPress={() => canGoForward && setCurrentIndex((value) => value + 1)}
                disabled={!canGoForward}
                accessibilityRole="button"
                accessibilityLabel="Go to next position"
                accessibilityState={{ disabled: !canGoForward }}
                hitSlop={8}>
                <Text style={styles.buttonText}>Next</Text>
              </Pressable>
              <Pressable
                style={canGoForward ? styles.secondaryButton : styles.disabledButton}
                onPress={() => canGoForward && setCurrentIndex(positions.length - 1)}
                disabled={!canGoForward}
                accessibilityRole="button"
                accessibilityLabel="Go to last position"
                accessibilityState={{ disabled: !canGoForward }}
                hitSlop={8}>
                <Text style={styles.buttonText}>Last</Text>
              </Pressable>
            </View>

            {moves.length > 0 ? (
              <View style={styles.card}>
                <Text style={styles.cardTitle}>Moves</Text>
                <Text style={styles.body}>{moves.join(' ')}</Text>
              </View>
            ) : null}
          </>
        ) : null}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: { flex: 1 },
  content: { padding: Spacing.three, gap: Spacing.two, alignItems: 'center' },
  title: { fontSize: 22, fontWeight: '700', textAlign: 'center' },
  body: { fontSize: 13, textAlign: 'center', opacity: 0.8 },
  status: { fontSize: 14, textAlign: 'center', fontWeight: '600' },
  error: { fontSize: 13, textAlign: 'center', color: ScreenChrome.error, fontWeight: '600' },
  input: {
    width: '100%',
    minHeight: Spacing.seven - Spacing.two,
    borderWidth: 1,
    borderColor: ScreenChrome.disabled,
    borderRadius: 10,
    padding: Spacing.two,
    fontSize: 13,
    fontFamily: 'monospace',
  },
  boardWrapper: { width: '100%', alignItems: 'center' },
  engineCard: {
    width: '100%',
    padding: Spacing.two,
    borderRadius: 12,
    backgroundColor: '#EAF1F8',
    gap: Spacing.one,
    alignItems: 'center',
  },
  engineName: { fontSize: 14, fontWeight: '700', textAlign: 'center' },
  engineDetail: { fontSize: 12, textAlign: 'center', opacity: 0.75 },
  fallbackText: { fontSize: 12, textAlign: 'center', color: '#8A4B00', fontWeight: '600' },
  controls: { width: '100%', flexDirection: 'row', gap: Spacing.two, justifyContent: 'center', flexWrap: 'wrap' },
  primaryButton: { paddingHorizontal: Spacing.three, paddingVertical: Spacing.two, borderRadius: 10, backgroundColor: ScreenChrome.primary, minWidth: Spacing.seven - Spacing.two, alignItems: 'center' },
  secondaryButton: { paddingHorizontal: Spacing.three, paddingVertical: Spacing.two, borderRadius: 10, backgroundColor: ScreenChrome.secondary, minWidth: Spacing.seven - Spacing.three - Spacing.five - Spacing.two, alignItems: 'center' },
  disabledButton: { paddingHorizontal: Spacing.three, paddingVertical: Spacing.two, borderRadius: 10, backgroundColor: ScreenChrome.disabled, minWidth: Spacing.seven - Spacing.three - Spacing.five - Spacing.two, alignItems: 'center' },
  buttonText: { color: ScreenChrome.onPrimary, fontWeight: '600', fontSize: 14 },
  card: { width: '100%', padding: Spacing.two, borderRadius: 12, backgroundColor: '#F4F4F6', gap: Spacing.two },
  cardTitle: { fontSize: 16, fontWeight: '700' },
});
