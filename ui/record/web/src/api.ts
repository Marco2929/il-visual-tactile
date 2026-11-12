let cachedToken: string | null = null

export async function ensureToken(): Promise<string> {
  if (cachedToken) return cachedToken
  const res = await fetch('/api/session', { cache: 'no-store' })
  if (!res.ok) throw new Error(`Session failed (${res.status})`)
  const data = (await res.json()) as { ok: boolean; token: string }
  cachedToken = data.token
  return cachedToken
}

export async function apiGet<T>(url: string): Promise<T> {
  const res = await fetch(url, { cache: 'no-store' })
  const data = await res.json()
  if (!res.ok) {
    throw new Error(data?.error || `GET ${url} failed (${res.status})`)
  }
  return data as T
}

export async function apiPost<T>(url: string, body: unknown = {}): Promise<T> {
  const token = await ensureToken()
  let res = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-WB-Token': token,
    },
    body: JSON.stringify(body),
  })
  if (res.status === 403) {
    cachedToken = null
    const fresh = await ensureToken()
    res = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-WB-Token': fresh,
      },
      body: JSON.stringify(body),
    })
  }
  const data = await res.json()
  if (!res.ok) {
    throw new Error(data?.error || `POST ${url} failed (${res.status})`)
  }
  return data as T
}
