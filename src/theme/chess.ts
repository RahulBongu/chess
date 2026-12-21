export const ChessColors = {
  lightSquare: '#F0D9B5',
  darkSquare: '#B58863',
  selected: 'rgba(20, 85, 30, 0.45)',
  legalMove: 'rgba(20, 85, 30, 0.28)',
  legalCapture: 'rgba(180, 40, 40, 0.32)',
  check: 'rgba(220, 40, 40, 0.45)',
  whitePiece: '#FFFFFF',
  blackPiece: '#111111',
} as const;

export const PIECE_NAMES: Record<string, string> = {
  p: 'pawn',
  n: 'knight',
  b: 'bishop',
  r: 'rook',
  q: 'queen',
  k: 'king',
};

export type SquarePieceLike = {
  color: string;
  type: string;
};

/**
 * Screen-reader label for a board square, e.g. "e4, White pawn".
 * Empty squares are labelled with the square name only; the square's
 * hint conveys whether it is an empty or legal destination square.
 */
export function squareAccessibilityLabel(
  square: string,
  piece: SquarePieceLike | null | undefined,
): string {
  if (!piece) return square;
  const colorName = piece.color === 'w' ? 'White' : 'Black';
  const pieceName = PIECE_NAMES[piece.type] ?? piece.type;
  return `${square}, ${colorName} ${pieceName}`;
}

/**
 * Parses a single-character FEN piece symbol (e.g. 'P', 'k') into the
 * `{ color, type }` shape used by board labels and glyphs.
 */
export function pieceFromSymbol(symbol: string | null | undefined): SquarePieceLike | null {
  if (!symbol || symbol.length !== 1) return null;
  const type = symbol.toLowerCase();
  if (!(type in PIECE_NAMES)) return null;
  const color = symbol === symbol.toUpperCase() ? 'w' : 'b';
  return { color, type };
}

/**
 * Unicode glyph for a single-character FEN piece symbol, or an empty string
 * when the square is empty or the symbol is unrecognized.
 */
export function pieceGlyphForSymbol(symbol: string | null | undefined): string {
  const piece = pieceFromSymbol(symbol);
  if (!piece) return '';
  return PIECE_GLYPHS[`${piece.color}${piece.type}`] ?? '';
}

export const PIECE_GLYPHS: Record<string, string> = {
  wp: '♙',
  wn: '♘',
  wb: '♗',
  wr: '♖',
  wq: '♕',
  wk: '♔',
  bp: '♟',
  bn: '♞',
  bb: '♝',
  br: '♜',
  bq: '♛',
  bk: '♚',
};