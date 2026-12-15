/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { PIECE_NAMES, squareAccessibilityLabel } from '../src/theme/chess.ts';

describe('board square accessibility labels', () => {
  it('labels an empty square with its name only', () => {
    assert.equal(squareAccessibilityLabel('e4', null), 'e4');
    assert.equal(squareAccessibilityLabel('a1', undefined), 'a1');
  });

  it('uses full colour and piece names', () => {
    assert.equal(squareAccessibilityLabel('e4', { color: 'w', type: 'p' }), 'e4, White pawn');
    assert.equal(squareAccessibilityLabel('e8', { color: 'b', type: 'k' }), 'e8, Black king');
    assert.equal(squareAccessibilityLabel('g1', { color: 'w', type: 'n' }), 'g1, White knight');
  });

  it('names every piece type for both colours', () => {
    assert.deepEqual(Object.keys(PIECE_NAMES).sort(), ['b', 'k', 'n', 'p', 'q', 'r']);
    for (const [type, name] of Object.entries(PIECE_NAMES)) {
      assert.equal(squareAccessibilityLabel('d5', { color: 'w', type }), `d5, White ${name}`);
      assert.equal(squareAccessibilityLabel('d5', { color: 'b', type }), `d5, Black ${name}`);
    }
  });

  it('falls back to the raw type code for an unknown piece type', () => {
    assert.equal(squareAccessibilityLabel('c3', { color: 'w', type: 'x' }), 'c3, White x');
  });
});
