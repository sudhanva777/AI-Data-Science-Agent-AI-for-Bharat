import { toast } from "react-hot-toast";
const loadingStates: Map<string, string> = new Map();

export const uiFeedback = {
    showLoading(id: string, msg = "Working...") {
        const tid = toast.loading(msg);
        loadingStates.set(id, tid);
        return tid;
    },
    hideLoading(id: string) {
        const tid = loadingStates.get(id);
        if (tid) {
            toast.dismiss(tid);
            loadingStates.delete(id);
        }
    },
    toastSuccess: (msg: string) => toast.success(msg, { duration: 3000 }),
    toastError: (msg: string) => toast.error(msg, { duration: 5000 }),
};
