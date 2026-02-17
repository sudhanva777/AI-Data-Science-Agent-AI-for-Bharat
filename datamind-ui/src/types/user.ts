export interface User {
    id: string
    name: string
    email: string
    plan: 'free' | 'pro' | 'enterprise'
}

export interface AuthResponse {
    user: User
    access_token: string
    refresh_token: string
}
