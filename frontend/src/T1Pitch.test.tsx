import { describe, expect, it } from 'vitest';
import { project } from './T1Pitch';

const frame = {
  frame: 0,
  eligible: true,
  players: [],
  owner: null,
  ball: null,
  pitch: { h: [1, 0, 0, 0, 1, 0, 0, 0.01, 1], region: [], source: 'landmarks' },
};

describe('T1 pitch', () => {
  it('projects native coordinates by homogeneous division', () => {
    expect(project(frame, [105, 100])).toEqual([52.5, 50]);
  });

  it('hides missing, filtered, off-field and behind-camera projections', () => {
    expect(project({ ...frame, pitch: null }, [10, 20])).toBeNull();
    expect(project({ ...frame, eligible: false }, [10, 20])).toBeNull();
    expect(project(frame, [170, 25])).toBeNull();
    expect(project(frame, [-10, -200])).toBeNull();
    expect(project(frame, [10, -100])).toBeNull();
  });
});
