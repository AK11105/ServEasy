export type Kind = '' | 'ok' | 'bad' | 'warn' | 'info';

export interface NodeDef {
  id: string; label: string; sub?: string; x: number; y: number; w?: number; h?: number;
  icon?: string; shape?: 'card' | 'pill'; dim?: boolean; kind?: Kind; hidden?: boolean;
}
export interface EdgeDef { id: string; from: string; to: string; how?: string; dashed?: boolean; label?: string; hidden?: boolean }
export interface TokenDef { id: string; label: string; kind?: Kind; at?: string; hidden?: boolean }
export interface BadgeDef { id: string; node: string; text: string; kind?: Kind; dx?: number; dy?: number }

/** A scripted action inside a step. `t` is an offset (seconds) from the start of the step. */
export type Act = { do: string; t?: number; [k: string]: any };

export interface Step { at?: string | string[]; title: string; text: string; acts?: Act[]; hold?: number }

export interface SceneDef {
  id: string; label: string; w: number; h: number;
  mode: 'pin' | 'play';          // pin: scroll scrubs it; play: runs once when it enters the screen
  loop?: boolean; bare?: boolean; // bare: no caption or controls, decorative
  scroll?: number;               // px of scroll per second of animation (pin mode)
  zones?: [number, number, number, number, string][];
  nodes: NodeDef[]; edges: EdgeDef[]; tokens: TokenDef[]; badges?: BadgeDef[];
  extra?: string;                // raw SVG for custom parts, elements use data-id and may start hidden
  steps: Step[]; note?: string;
}
