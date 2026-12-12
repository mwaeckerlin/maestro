import { useEffect, useState } from 'react'
import {
  getSongWriterOptions, loadSongWriterChoice, REASONING_LABELS, saveSongWriterChoice, songWriterChoice, songWriterRequest,
  type SongWriterChoice, type SongWriterOptions,
} from '../../lib/songWriter'

const FIELD = 'mt-1 w-full rounded-lg border border-border bg-bg-tertiary p-2 text-xs text-text-primary'

export interface SongWriter {
  options: SongWriterOptions | null
  optionsError: string | null
  choice: SongWriterChoice
  request: SongWriterChoice
  setChoice: (change: SongWriterChoice) => void
}

export function useSongWriter(): SongWriter {
  const [options, setOptions] = useState<SongWriterOptions | null>(null)
  const [optionsError, setOptionsError] = useState<string | null>(null)
  const [choice, setStoredChoice] = useState<SongWriterChoice>(loadSongWriterChoice)
  useEffect(() => {
    let current = true
    getSongWriterOptions()
      .then(loaded => { if (current) setOptions(loaded) })
      .catch(error => { if (current) setOptionsError(error instanceof Error ? error.message : 'The song writer settings did not load.') })
    return () => { current = false }
  }, [])
  // the form shows what the browser keeps: both pass through songWriterChoice
  const setChoice = (change: SongWriterChoice) => setStoredChoice(previous => {
    const next = songWriterChoice({ ...previous, ...change })
    saveSongWriterChoice(next)
    return next
  })
  return { options, optionsError, choice, request: songWriterRequest(choice, options), setChoice }
}

export function SongWriterSettings({ writer }: { writer: SongWriter }) {
  const { options, optionsError, request, choice, setChoice } = writer
  const models = options?.models ?? (request.llm_model ? [request.llm_model] : [])
  const reasoning = options?.reasoning ?? Object.keys(REASONING_LABELS)
  // a stored choice the server no longer offers gives way to its default, visibly
  const retiredModel = options && choice.llm_model && !options.models.includes(choice.llm_model) ? choice.llm_model : null
  const retiredReasoning = options && choice.reasoning && !options.reasoning.includes(choice.reasoning) ? choice.reasoning : null
  return <fieldset className="space-y-2 rounded-lg border border-border p-3">
    <legend className="px-1 text-[11px] uppercase tracking-wider text-text-muted">Song writer</legend>
    <label className="block text-[11px] text-text-muted">Language model
      <select aria-label="Language model" className={FIELD} value={request.llm_model ?? ''} disabled={!options}
        onChange={event => setChoice({ llm_model: event.target.value })}>
        {models.map(model => <option key={model} value={model}>{model}</option>)}
      </select>
    </label>
    {retiredModel && <p role="status" className="text-[10px] leading-snug text-text-muted">
      The language model {retiredModel} you chose before is no longer offered, so the song writer uses {request.llm_model}.</p>}
    <label className="block text-[11px] text-text-muted">Thinking
      <select aria-label="Thinking" className={FIELD} value={request.reasoning ?? 'default'} disabled={!options}
        onChange={event => setChoice({ reasoning: event.target.value })}>
        {reasoning.map(level => <option key={level} value={level}>{REASONING_LABELS[level] ?? level}</option>)}
      </select>
    </label>
    {retiredReasoning && <p role="status" className="text-[10px] leading-snug text-text-muted">
      The thinking level {REASONING_LABELS[retiredReasoning] ?? retiredReasoning} you chose before is no longer offered, so the song writer uses {REASONING_LABELS[request.reasoning ?? 'default'] ?? request.reasoning}.</p>}
    <label className="block text-[11px] text-text-muted">Max tokens
      <input aria-label="Max tokens" type="number" min={1} step={1} className={FIELD}
        value={choice.max_tokens ?? ''} placeholder={options ? String(options.max_tokens) : undefined}
        onChange={event => {
          const value = event.target.value === '' ? undefined : Number(event.target.value)
          setChoice({ max_tokens: value })
        }} />
    </label>
    <p className="text-[10px] leading-snug text-text-muted">Max tokens limits thinking and the song together, and the model divides them. A song needs about 1024 tokens, so more thinking needs a higher limit and more time.</p>
    {optionsError && <p role="alert" className="text-[10px] leading-snug text-red-400">{optionsError}</p>}
  </fieldset>
}
