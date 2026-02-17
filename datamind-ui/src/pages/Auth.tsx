import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { useAuthStore } from '@/store/authStore'
import { authApi } from '@/api/endpoints'
import { Brain, Eye, EyeOff, Loader2, Sparkles, ArrowRight, Lock, Mail, User } from 'lucide-react'

type View = 'login' | 'register' | 'forgot'

export default function Auth() {
    const [view, setView] = useState<View>('login')
    const [email, setEmail] = useState('')
    const [password, setPassword] = useState('')
    const [name, setName] = useState('')
    const [confirmPassword, setConfirmPassword] = useState('')
    const [showPassword, setShowPassword] = useState(false)
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState('')
    const [forgotSent, setForgotSent] = useState(false)
    const navigate = useNavigate()
    const setAuth = useAuthStore((s) => s.setAuth)

    const handleLogin = async (e: React.FormEvent) => {
        e.preventDefault()
        setLoading(true); setError('')
        try {
            const data = await authApi.login(email, password)
            setAuth(data.user, data.access_token, data.refresh_token)
            navigate('/')
        } catch (err) { setError((err as Error).message) }
        finally { setLoading(false) }
    }

    const handleRegister = async (e: React.FormEvent) => {
        e.preventDefault()
        if (password !== confirmPassword) { setError('Passwords do not match'); return }
        setLoading(true); setError('')
        try {
            const data = await authApi.register(name, email, password)
            setAuth(data.user, data.access_token, data.refresh_token)
            navigate('/')
        } catch (err) { setError((err as Error).message) }
        finally { setLoading(false) }
    }

    const handleForgot = async (e: React.FormEvent) => {
        e.preventDefault()
        setLoading(true); setError('')
        try {
            await authApi.forgotPassword(email)
            setForgotSent(true)
        } catch (err) { setError((err as Error).message) }
        finally { setLoading(false) }
    }

    const handleDemo = () => {
        setAuth(
            { id: 'demo', name: 'Demo User', email: 'demo@datamind.ai', plan: 'pro' },
            'demo-token-datamind-2024',
            'demo-refresh-token'
        )
        navigate('/')
    }

    const passwordStrength = () => {
        let s = 0
        if (password.length >= 8) s++
        if (/[A-Z]/.test(password)) s++
        if (/[0-9]/.test(password)) s++
        if (/[^A-Za-z0-9]/.test(password)) s++
        return s
    }

    const inputWrapperStyle = "relative group";
    const inputStyle = `
        w-full bg-white/[0.03] border border-white/10 rounded-xl px-10 py-3 text-sm text-white
        placeholder:text-neutral-500 outline-none
        focus:bg-white/[0.05] focus:border-indigo-500/50 focus:ring-4 focus:ring-indigo-500/10
        transition-all duration-300
    `;
    const iconStyle = "absolute left-3 top-1/2 -translate-y-1/2 text-neutral-500 group-focus-within:text-indigo-400 transition-colors duration-300";

    return (
        <div
            className="min-h-screen flex items-center justify-center relative overflow-hidden"
            style={{
                background: "#080b14",
            }}
        >
            {/* Ambient Background Effects */}
            <div className="absolute inset-0 bg-[radial-gradient(circle_at_50%_0%,rgba(99,102,241,0.15),transparent_50%)]" />
            <div className="absolute top-[-20%] right-[-10%] w-[600px] h-[600px] bg-indigo-600/10 rounded-full blur-[120px]" />
            <div className="absolute bottom-[-20%] left-[-10%] w-[600px] h-[600px] bg-purple-600/10 rounded-full blur-[120px]" />

            {/* Grid overlay */}
            <div
                className="absolute inset-0 pointer-events-none opacity-20"
                style={{
                    backgroundImage: `linear-gradient(rgba(255,255,255,0.05) 1px, transparent 1px),
                            linear-gradient(90deg, rgba(255,255,255,0.05) 1px, transparent 1px)`,
                    backgroundSize: '40px 40px',
                    maskImage: 'radial-gradient(circle at center, black 40%, transparent 100%)'
                }}
            />

            <motion.div
                initial={{ opacity: 0, scale: 0.95, y: 20 }}
                animate={{ opacity: 1, scale: 1, y: 0 }}
                transition={{ duration: 0.4, ease: "easeOut" }}
                className="relative w-full max-w-[440px] p-1"
            >
                {/* Glass Card Container */}
                <div
                    className="relative rounded-3xl p-8 md:p-10 overflow-hidden"
                    style={{
                        background: "rgba(255, 255, 255, 0.03)",
                        backdropFilter: "blur(20px)",
                        border: "1px solid rgba(255, 255, 255, 0.08)",
                        boxShadow: "0 25px 50px -12px rgba(0, 0, 0, 0.5)"
                    }}
                >
                    {/* Top Glow Line */}
                    <div className="absolute top-0 left-0 right-0 h-[1px] bg-gradient-to-r from-transparent via-indigo-500 to-transparent opacity-50" />

                    {/* Header */}
                    <div className="flex flex-col items-center mb-10">
                        <motion.div
                            whileHover={{ scale: 1.05, rotate: 5 }}
                            className="w-16 h-16 rounded-2xl bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-lg shadow-indigo-500/30 mb-6"
                        >
                            <Brain size={32} className="text-white" />
                        </motion.div>
                        <h1 className="font-display font-bold text-3xl text-white mb-2 tracking-tight">DataMind AI</h1>
                        <p className="text-neutral-400 text-sm">Your AI Data Science Employee</p>
                    </div>

                    {/* Tab Switcher */}
                    {view !== 'forgot' && (
                        <div className="flex bg-white/[0.03] p-1 rounded-xl mb-8 border border-white/5">
                            {(['login', 'register'] as View[]).map((v) => (
                                <button
                                    key={v}
                                    onClick={() => { setView(v); setError('') }}
                                    className="flex-1 py-2 text-sm font-medium rounded-lg capitalize transition-all duration-300 relative"
                                    style={{
                                        color: view === v ? 'white' : 'rgba(255,255,255,0.5)',
                                    }}
                                >
                                    {view === v && (
                                        <motion.div
                                            layoutId="activeTab"
                                            className="absolute inset-0 bg-white/10 rounded-lg shadow-sm backdrop-blur-sm"
                                            transition={{ type: "spring", stiffness: 300, damping: 30 }}
                                        />
                                    )}
                                    <span className="relative z-10">{v}</span>
                                </button>
                            ))}
                        </div>
                    )}

                    {/* Error */}
                    <AnimatePresence>
                        {error && (
                            <motion.div
                                initial={{ opacity: 0, height: 0, marginBottom: 0 }}
                                animate={{ opacity: 1, height: "auto", marginBottom: 24 }}
                                exit={{ opacity: 0, height: 0, marginBottom: 0 }}
                                className="overflow-hidden"
                            >
                                <div className="rounded-xl p-3 bg-rose-500/10 border border-rose-500/20 text-rose-300 text-sm flex items-center gap-2">
                                    <div className="w-1.5 h-1.5 rounded-full bg-rose-500 shrink-0" />
                                    {error}
                                </div>
                            </motion.div>
                        )}
                    </AnimatePresence>

                    <AnimatePresence mode="wait">
                        {/* LOGIN */}
                        {view === 'login' && (
                            <motion.form
                                key="login"
                                initial={{ opacity: 0, x: -20 }}
                                animate={{ opacity: 1, x: 0 }}
                                exit={{ opacity: 0, x: 20 }}
                                onSubmit={handleLogin}
                                className="flex flex-col gap-4"
                            >
                                <div className={inputWrapperStyle}>
                                    <Mail size={18} className={iconStyle} />
                                    <input type="email" placeholder="Email Address" value={email} onChange={(e) => setEmail(e.target.value)} required className={inputStyle} />
                                </div>
                                <div className={inputWrapperStyle}>
                                    <Lock size={18} className={iconStyle} />
                                    <input type={showPassword ? 'text' : 'password'} placeholder="Password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={8} className={inputStyle} />
                                    <button type="button" onClick={() => setShowPassword(!showPassword)} className="absolute right-4 top-1/2 -translate-y-1/2 text-neutral-500 hover:text-white transition-colors">
                                        {showPassword ? <EyeOff size={18} /> : <Eye size={18} />}
                                    </button>
                                </div>

                                <div className="flex justify-end mt-1">
                                    <button type="button" onClick={() => { setView('forgot'); setError('') }} className="text-xs font-medium text-neutral-400 hover:text-indigo-400 transition-colors">
                                        Forgot password?
                                    </button>
                                </div>

                                <button
                                    type="submit"
                                    disabled={loading}
                                    className="w-full rounded-xl py-3 text-sm font-bold text-white shadow-lg shadow-indigo-500/25 flex items-center justify-center gap-2 group overflow-hidden relative mt-2"
                                    style={{
                                        background: 'linear-gradient(135deg, #6366f1, #8b5cf6)',
                                    }}
                                >
                                    <div className="absolute inset-0 bg-white/20 translate-y-full group-hover:translate-y-0 transition-transform duration-300" />
                                    {loading ? <Loader2 size={18} className="animate-spin" /> : <>Sign In <ArrowRight size={18} className="group-hover:translate-x-1 transition-transform" /></>}
                                </button>
                            </motion.form>
                        )}

                        {/* REGISTER */}
                        {view === 'register' && (
                            <motion.form
                                key="register"
                                initial={{ opacity: 0, x: 20 }}
                                animate={{ opacity: 1, x: 0 }}
                                exit={{ opacity: 0, x: -20 }}
                                onSubmit={handleRegister}
                                className="flex flex-col gap-4"
                            >
                                <div className={inputWrapperStyle}>
                                    <User size={18} className={iconStyle} />
                                    <input placeholder="Full Name" value={name} onChange={(e) => setName(e.target.value)} required minLength={2} className={inputStyle} />
                                </div>
                                <div className={inputWrapperStyle}>
                                    <Mail size={18} className={iconStyle} />
                                    <input type="email" placeholder="Email Address" value={email} onChange={(e) => setEmail(e.target.value)} required className={inputStyle} />
                                </div>
                                <div className="space-y-4">
                                    <div className={inputWrapperStyle}>
                                        <Lock size={18} className={iconStyle} />
                                        <input type="password" placeholder="Create Password" value={password} onChange={(e) => setPassword(e.target.value)} required minLength={8} className={inputStyle} />
                                    </div>
                                    {password && (
                                        <div className="flex gap-1.5 px-2">
                                            {[0, 1, 2, 3].map((i) => (
                                                <div
                                                    key={i}
                                                    className="h-1 flex-1 rounded-full transition-all duration-300"
                                                    style={{
                                                        backgroundColor: i < passwordStrength()
                                                            ? ['#f43f5e', '#fbbf24', '#38bdf8', '#34d399'][passwordStrength() - 1]
                                                            : 'rgba(255,255,255,0.1)'
                                                    }}
                                                />
                                            ))}
                                        </div>
                                    )}
                                    <div className={inputWrapperStyle}>
                                        <Lock size={18} className={iconStyle} />
                                        <input type="password" placeholder="Confirm Password" value={confirmPassword} onChange={(e) => setConfirmPassword(e.target.value)} required className={inputStyle} />
                                    </div>
                                </div>

                                <button
                                    type="submit"
                                    disabled={loading}
                                    className="w-full mt-4 rounded-xl py-3 text-sm font-bold text-white shadow-lg shadow-indigo-500/25 flex items-center justify-center gap-2 group overflow-hidden relative"
                                    style={{
                                        background: 'linear-gradient(135deg, #6366f1, #8b5cf6)',
                                    }}
                                >
                                    <div className="absolute inset-0 bg-white/20 translate-y-full group-hover:translate-y-0 transition-transform duration-300" />
                                    {loading ? <Loader2 size={18} className="animate-spin" /> : <>Create Account <ArrowRight size={18} className="group-hover:translate-x-1 transition-transform" /></>}
                                </button>
                            </motion.form>
                        )}

                        {/* FORGOT */}
                        {view === 'forgot' && (
                            <motion.div key="forgot" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                                {forgotSent ? (
                                    <div className="text-center py-8">
                                        <div className="w-16 h-16 rounded-full bg-emerald-500/10 flex items-center justify-center mx-auto mb-4 border border-emerald-500/20">
                                            <div className="text-3xl">✓</div>
                                        </div>
                                        <h3 className="text-white font-bold text-lg mb-2">Check your email</h3>
                                        <p className="text-sm text-neutral-400 mb-6 leading-relaxed">We've sent a password reset link to<br /><span className="text-white font-medium">{email}</span></p>
                                        <button onClick={() => { setView('login'); setForgotSent(false) }} className="text-sm font-medium text-indigo-400 hover:text-indigo-300 transition-colors">
                                            Return to Sign In
                                        </button>
                                    </div>
                                ) : (
                                    <form onSubmit={handleForgot} className="flex flex-col gap-4">
                                        <div className="text-center mb-4">
                                            <h3 className="text-white font-medium mb-1">Reset Password</h3>
                                            <p className="text-sm text-neutral-400">Enter your email to receive a reset link</p>
                                        </div>
                                        <div className={inputWrapperStyle}>
                                            <Mail size={18} className={iconStyle} />
                                            <input type="email" placeholder="Email Address" value={email} onChange={(e) => setEmail(e.target.value)} required className={inputStyle} />
                                        </div>
                                        <button
                                            type="submit"
                                            disabled={loading}
                                            className="w-full mt-2 rounded-xl py-3 text-sm font-bold text-white shadow-lg shadow-indigo-500/25 flex items-center justify-center gap-2 transition-transform hover:scale-[1.02] active:scale-[0.98]"
                                            style={{
                                                background: 'linear-gradient(135deg, #6366f1, #8b5cf6)',
                                            }}
                                        >
                                            {loading ? <Loader2 size={18} className="animate-spin" /> : 'Send Reset Link'}
                                        </button>
                                        <button type="button" onClick={() => setView('login')} className="text-xs font-medium text-neutral-400 hover:text-white mt-4 transition-colors">
                                            Back to Login
                                        </button>
                                    </form>
                                )}
                            </motion.div>
                        )}
                    </AnimatePresence>
                </div>

                {/* Demo Link */}
                <div className="mt-8 text-center">
                    <button
                        onClick={handleDemo}
                        className="inline-flex items-center gap-2 px-6 py-2 rounded-full text-xs font-medium text-white/50 hover:text-white hover:bg-white/5 transition-all duration-300 border border-transparent hover:border-white/10"
                    >
                        <Sparkles size={14} /> Skip Loop & Try Demo Mode
                    </button>
                </div>
            </motion.div>
        </div>
    )
}
