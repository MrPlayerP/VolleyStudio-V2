import type { SwitchSidesMode } from '../api/types'
import { parseRoster } from './roster'

export interface MatchSetupValues {
  home: string
  away: string
  jersey: string
  switchMode: SwitchSidesMode
  setNumber: number
  homeRoster: string
  awayRoster: string
}

export const DEFAULT_SETUP: MatchSetupValues = {
  home: 'Home', away: 'Away', jersey: '', switchMode: 'auto', setNumber: 1, homeRoster: '', awayRoster: '',
}

export const SWITCH_LABELS: Record<SwitchSidesMode, string> = {
  auto: 'Auto: rules + kit colors',
  every_set: 'Every set, and at 8 in set 5 (FIVB, NCAA Rule 18.2.1.2)',
  after_set_2: 'After set 2 only (NCAA women)',
  never: 'Never (USAV default)',
}

export function jerseyValid(jersey: string): boolean {
  const n = Number(jersey)
  return jersey === '' || (Number.isInteger(n) && n >= 1 && n <= 99)
}

/** True when every field of the setup can be sent to the API. */
export function setupValid(v: MatchSetupValues): boolean {
  return jerseyValid(v.jersey) && parseRoster(v.homeRoster).errors.length === 0 && parseRoster(v.awayRoster).errors.length === 0
}
