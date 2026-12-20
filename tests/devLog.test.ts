/// <reference types="node" />
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { devLog, isDevLogEnabled } from '../src/utils/devLog.ts';

describe('devLog gate', () => {
  it('does not throw and stays silent when __DEV__ is undefined (Node/tests)', () => {
    const originalLog = console.log;
    const captured: string[] = [];
    console.log = (...args: unknown[]) => {
      captured.push(args.map(String).join(' '));
    };
    try {
      devLog('diagnostic probe');
      assert.equal(isDevLogEnabled(), false);
      assert.deepEqual(captured, [], 'nothing must be logged outside development builds');
    } finally {
      console.log = originalLog;
    }
  });

  it('emits when __DEV__ is true', () => {
    const globalRef = globalThis as Record<string, unknown>;
    const hadDev = '__DEV__' in globalRef;
    const previousDev = globalRef.__DEV__;
    const originalLog = console.log;
    const captured: string[] = [];
    console.log = (...args: unknown[]) => {
      captured.push(args.map(String).join(' '));
    };
    globalRef.__DEV__ = true;
    try {
      devLog('frame received', 'LiveCameraDiag');
      assert.equal(isDevLogEnabled(), true);
      assert.deepEqual(captured, ['[LiveCameraDiag] frame received']);
    } finally {
      console.log = originalLog;
      if (hadDev) {
        globalRef.__DEV__ = previousDev;
      } else {
        delete globalRef.__DEV__;
      }
    }
  });
});
