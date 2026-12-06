import type { SceneDef } from './types';
import { request, asyncFlow, jobstates, pipeline } from './flows1';
import { layers, deploy, topology, journey } from './flows2';
import { hero, tree, strategies, timeline, observe, auth, status } from './art';

export const SCENES: Record<string, SceneDef> = Object.fromEntries(
  [request, asyncFlow, jobstates, pipeline, layers, deploy, topology, journey, hero, tree, strategies, timeline, observe, auth, status].map((s) => [s.id, s]),
);
