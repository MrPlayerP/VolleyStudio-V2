import type { Roster } from '../api/types'

export const MAX_NAME = 40

export interface ParsedRoster {
  roster: Roster
  errors: string[]
}

/** Parse one `7 Jane Doe` per line (also `#7`, `7: Jane Doe`, `7, Jane Doe`). Blank lines are ignored. */
export function parseRoster(text: string): ParsedRoster {
  const roster: Roster = {}
  const errors: string[] = []
  text.split(/\r?\n/).forEach((raw, i) => {
    const line = raw.trim()
    if (!line) return
    const at = `Line ${i + 1}`
    const m = /^#?\s*(\d+)\s*[:,-]?\s*(.*)$/.exec(line)
    if (!m) return void errors.push(`${at}: start with the jersey number, like "7 Jane Doe".`)
    const num = Number(m[1])
    const name = m[2].replace(/\s+/g, ' ').trim()
    if (num < 1 || num > 99) errors.push(`${at}: jersey number must be 1 to 99.`)
    else if (!name) errors.push(`${at}: add a name after #${num}.`)
    else if (name.length > MAX_NAME) errors.push(`${at}: name is longer than ${MAX_NAME} characters.`)
    else if (name.includes(';')) errors.push(`${at}: names cannot contain a semicolon.`)
    else if (String(num) in roster) errors.push(`${at}: #${num} is listed twice.`)
    else roster[String(num)] = name
  })
  return { roster, errors }
}

export function rosterToText(roster: Roster): string {
  return Object.entries(roster)
    .sort(([a], [b]) => Number(a) - Number(b))
    .map(([n, name]) => `${n} ${name}`)
    .join('\n')
}
