import triton
import triton.language as tl


@triton.jit
def _clear_prefix(scores, starts, width, row_stride, col_stride, start_stride,
                  block: tl.constexpr):
    row = tl.program_id(0)
    begin = tl.program_id(1) * block
    stop = tl.minimum(tl.load(starts + row * start_stride), width)
    if begin < stop:
        col = begin + tl.arange(0, block)
        tl.store(scores + row * row_stride + col * col_stride,
                 -float("inf"), mask=col < stop)


def clear_prefix(scores, starts):
    rows, width = scores.shape
    if rows and width:
        _clear_prefix[(rows, triton.cdiv(width, 512))](
            scores, starts, width, *scores.stride(), starts.stride(0), block=512)
