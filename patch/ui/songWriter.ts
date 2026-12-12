// The writers with a choice of model, thinking and token limit, kept in the
// browser like the speech writer's: Write Song, whose requests serve both song
// writers, Studio's Write Song and the Director's music track, and the prompt
// enhancement beside the prompt; their requests and their errors.

// Writing has no limit of its own here: the server ends a model that does not
// answer within its read timeout with <writer>.timeout.
const OPTIONS_TIMEOUT_MS = 10_000

// What differs between the writers: where the choice is kept, where the
// server's offer comes from, and the words of the settings.
export interface WriterKind {
  key: string
  optionsUrl: string
  legend: string
  name: string
  optionsFailed: string
  hint: string
}

export const SONG_WRITER: WriterKind = {
  key: 'maestro_song_writer',
  optionsUrl: '/api/v1/llm/write-song/options',
  legend: 'Song writer',
  name: 'the song writer',
  optionsFailed: 'The song writer settings did not load',
  hint: 'Max tokens limits thinking and the song together, and the model divides them. A song needs about 1024 tokens, so more thinking needs a higher limit and more time.',
}

export const PROMPT_ENHANCER: WriterKind = {
  key: 'maestro_prompt_enhancer',
  optionsUrl: '/api/v1/llm/enhance-prompt/options',
  legend: 'Prompt enhancement',
  name: 'the prompt enhancement',
  optionsFailed: 'The prompt enhancement settings did not load',
  hint: 'Max tokens limits thinking and the prompt together, and the model divides them. More thinking needs a higher limit and more time. Left empty, a request the studio gives more tokens, such as for speech, keeps them.',
}

export const REASONING_LABELS: Record<string, string> = {
  default: "Model's default",
  off: 'Off',
  low: 'Low',
  medium: 'Medium',
  high: 'High',
}

export interface SongWriterOptions {
  provider: string
  models: string[]
  model: string
  reasoning: string[]
  default_reasoning: string
  max_tokens: number
}

export interface SongWriterChoice {
  llm_model?: string
  reasoning?: string
  max_tokens?: number
}

export interface SongWriteParams extends SongWriterChoice {
  description: string
  instrumental?: boolean
  duration_seconds?: number
  seed?: number
  reference_image_path?: string
  model_type?: string
}

export function songWriterChoice(value: unknown): SongWriterChoice {
  const stored = (value && typeof value === 'object' ? value : {}) as Record<string, unknown>
  const maxTokens = Number(stored.max_tokens)
  return {
    llm_model: typeof stored.llm_model === 'string' && stored.llm_model ? stored.llm_model : undefined,
    reasoning: typeof stored.reasoning === 'string' && stored.reasoning ? stored.reasoning : undefined,
    max_tokens: stored.max_tokens !== undefined && Number.isInteger(maxTokens) && maxTokens > 0 ? maxTokens : undefined,
  }
}

export function loadSongWriterChoice(kind: WriterKind = SONG_WRITER): SongWriterChoice {
  try { return songWriterChoice(JSON.parse(localStorage.getItem(kind.key) || '{}')) }
  catch { return songWriterChoice({}) }
}

export function saveSongWriterChoice(choice: SongWriterChoice, kind: WriterKind = SONG_WRITER) {
  try { localStorage.setItem(kind.key, JSON.stringify(songWriterChoice(choice))) }
  catch { /* Browser storage can be unavailable. Keep the current form usable. */ }
}

// The stored choice where the server still offers it, the server's default otherwise.
export function songWriterRequest(choice: SongWriterChoice, options: SongWriterOptions | null): SongWriterChoice {
  if (!options) return songWriterChoice(choice)
  return {
    llm_model: choice.llm_model && options.models.includes(choice.llm_model) ? choice.llm_model : options.model,
    reasoning: choice.reasoning && options.reasoning.includes(choice.reasoning) ? choice.reasoning : options.default_reasoning,
    max_tokens: choice.max_tokens ?? options.max_tokens,
  }
}

type Params = Record<string, unknown>

export class SongWriterError extends Error {
  code: string
  params: Params
  status: number
  constructor(message: string, code: string, params: Params, status: number) {
    super(message)
    this.name = 'SongWriterError'
    this.code = code
    this.params = params
    this.status = status
  }
}

// The technical detail below the sentence: HTTP status, code and the figures of the request.
export function songWriterErrorDetail(error: unknown): string | null {
  if (!(error instanceof SongWriterError)) return null
  return [`HTTP ${error.status}`, error.code, ...Object.entries(error.params)
    .filter(([, value]) => value !== null && value !== undefined)
    .map(([name, value]) => `${name}: ${Array.isArray(value) ? value.join(', ') : String(value)}`)].join('\n')
}

// The server's sentence for its own errors, or null for any other answer.
function codedError(body: { detail?: unknown } | null, status: number, failed: string): SongWriterError | null {
  const detail = body?.detail
  if (!detail || typeof detail !== 'object' || typeof (detail as Params).code !== 'string') return null
  const { code, message, params } = detail as { code: string; message?: string; params?: Params }
  return new SongWriterError(message || failed, code, params ?? {}, status)
}

// The server's sentence for its own errors, the status and text for any other answer.
async function responseError(response: Response, failed: string): Promise<Error> {
  const body = await response.json().catch(() => null) as { detail?: unknown } | null
  const coded = codedError(body, response.status, failed)
  if (coded) return coded
  const detail = body?.detail
  const text = typeof detail === 'string' && detail ? detail : `Maestro answered with HTTP ${response.status}.`
  return new SongWriterError(`${failed}: ${text}`, 'http', { status: response.status }, response.status)
}

async function request(url: string, init: RequestInit, timeoutMs?: number): Promise<Response> {
  if (!navigator.onLine) throw new Error('Your browser is offline. Connect to the network, then try again.')
  try {
    return await fetch(url, timeoutMs ? { ...init, signal: AbortSignal.timeout(timeoutMs) } : init)
  } catch (error) {
    if (error instanceof DOMException && error.name === 'TimeoutError') {
      throw new Error(`Maestro did not answer within ${Math.round((timeoutMs ?? 0) / 1000)} s. Reload the page to try again.`)
    }
    throw new Error('Maestro does not answer. Try again in a few minutes.')
  }
}

const optionsRequests = new Map<string, Promise<SongWriterOptions>>()

// One request per page and writer for its settings and its requests; a failed one is asked again.
export function getSongWriterOptions(kind: WriterKind = SONG_WRITER): Promise<SongWriterOptions> {
  let optionsRequest = optionsRequests.get(kind.key)
  if (!optionsRequest) {
    optionsRequest = (async () => {
      const response = await request(kind.optionsUrl, {}, OPTIONS_TIMEOUT_MS)
      if (!response.ok) throw await responseError(response, kind.optionsFailed)
      return response.json() as Promise<SongWriterOptions>
    })().catch(error => {
      optionsRequests.delete(kind.key)
      throw error
    })
    optionsRequests.set(kind.key, optionsRequest)
  }
  return optionsRequest
}

// The choice a request carries: the stored one, checked against the server's offer where it loads.
export async function storedSongWriterRequest(kind: WriterKind = SONG_WRITER): Promise<SongWriterChoice> {
  const choice = loadSongWriterChoice(kind)
  try { return songWriterRequest(choice, await getSongWriterOptions(kind)) }
  catch { return songWriterChoice(choice) }
}

async function postWithChoice<T>(url: string, params: object, failed: string): Promise<T> {
  const response = await request(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...await storedSongWriterRequest(), ...params }),
  })
  if (!response.ok) throw await responseError(response, failed)
  return response.json() as Promise<T>
}

export function requestSong(url: string, params: SongWriteParams): Promise<{ style: string; lyrics: string; raw: string }> {
  return postWithChoice(url, params, 'Song writing failed')
}

export function requestDirectorMusic<T>(url: string, params: object): Promise<T> {
  return postWithChoice(url, params, 'Music generation failed')
}

// The prompt enhancement with the stored choice. Max tokens goes only where the
// user entered it: without it, a request the studio gives more tokens, such as
// the speech writer's, keeps them. Its error carries the server's sentence,
// which the studio shows after «Prompt enhancement failed:», and the writer's
// draft history, as upstream's request does.
export async function requestEnhancement<T>(url: string, params: object): Promise<T> {
  const choice = { ...await storedSongWriterRequest(PROMPT_ENHANCER), max_tokens: loadSongWriterChoice(PROMPT_ENHANCER).max_tokens }
  const response = await request(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...choice, ...params }),
  })
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: unknown } | null
    const detail = body?.detail
    const error = codedError(body, response.status, 'Enhancement failed')
      ?? new Error(typeof detail === 'string' && detail ? detail : 'Enhancement failed')
    throw Object.assign(error, { draft_history_id: response.headers.get('X-Maestro-Draft-History') || undefined })
  }
  return response.json() as Promise<T>
}
