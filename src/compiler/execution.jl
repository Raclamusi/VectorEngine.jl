# VE execution support

export @veda, vedaconvert, vefunction

## high-level @cuda interface

"""
    @veda [kwargs...] func(args...)

High-level interface for executing code on a Vector Engine. The `@veda` macro should prefix a call,
with `func` a callable function or object that should return nothing. It will be compiled to
a VE function upon first use, and to a certain extent arguments will be converted and
managed automatically using `vedaconvert`. Finally, a call to `vedacall` is
performed, scheduling a kernel launch on the current VEDA context.

Several keyword arguments are supported that influence the behavior of `@veda`.
- `launch`: whether to launch this kernel, defaults to `true`. If `false` the returned
  kernel object should be launched by calling it and passing arguments again.
- `dynamic`: use dynamic parallelism to launch device-side kernels, defaults to `false`.
- arguments that influence kernel compilation: see [`vefunction`](@ref) and
  [`dynamic_vefunction`](@ref)
- arguments that influence kernel launch: see [`VEDA.HostKernel`](@ref) and
  [`VEDA.DeviceKernel`](@ref)
"""
macro veda(ex...)
    # destructure the `@veda` expression
    call = ex[end]
    kwargs = ex[1:end-1]

    # destructure the kernel call
    Meta.isexpr(call, :call) || throw(ArgumentError("second argument to @veda should be a function call"))
    f = call.args[1]
    args = call.args[2:end]

    code = quote end
    vars, var_exprs = assign_args!(code, args)

    # group keyword argument
    macro_kwargs, compiler_kwargs, call_kwargs, other_kwargs =
        split_kwargs(kwargs,
                     [:launch],
                     [:name, :global_hooks, :device, :kernel],
                     [:stream])
    if !isempty(other_kwargs)
        key,val = first(other_kwargs).args
        throw(ArgumentError("Unsupported keyword argument '$key'"))
    end

    # handle keyword arguments that influence the macro's behavior
    launch = true
    for kwarg in macro_kwargs
        key,val = kwarg.args
        if key == :launch
            isa(val, Bool) || throw(ArgumentError("`launch` keyword argument to @veda should be a constant value"))
            launch = val::Bool
        else
            throw(ArgumentError("Unsupported keyword argument '$key'"))
        end
    end
    if !launch && !isempty(call_kwargs)
        error("@veda with launch=false does not support launch-time keyword arguments; use them when calling the kernel")
    end

    # FIXME: macro hygiene wrt. escaping kwarg values (this broke with 1.5)
    #        we esc() the whole thing now, necessitating gensyms...
    @gensym f_var kernel_f kernel_args kernel_tt kernel
    # regular, host-side kernel launch
    #
    # convert the function, its arguments, call the compiler and launch the kernel
    # while keeping the original arguments alive
    push!(code.args,
        quote
            $f_var = $f
            GC.@preserve $(vars...) $f_var begin
                local $kernel_f = $vedaconvert($f_var)
                local $kernel_args = map($vedaconvert, ($(var_exprs...),))
                local $kernel_tt = Tuple{map(Core.Typeof, $kernel_args)...}
                local $kernel = $vefunction($kernel_f, $kernel_tt; $(compiler_kwargs...))
                if $launch
                    $kernel($(var_exprs...); $(call_kwargs...))
                end
                $kernel
            end
         end)
    return esc(code)
end


## host to device value conversion

struct Adaptor end

# convert host pointers to device pointers
Adapt.adapt_storage(to::Adaptor, p::VEPtr{T}) where {T} = reinterpret(Ptr{T}, p)

## Base.RefValue isn't VE compatible, so provide a compatible alternative
#struct VERefValue{T} <: Ref{T}
#  x::T
#end
#Base.getindex(r::VERefValue) = r.x
#Adapt.adapt_structure(to::Adaptor, r::Base.RefValue) = VERefValue(adapt(to, r[]))

#Adapt.adapt_structure(to::Adaptor, x::Base.RefValue{T}) where {T} =
#    Base.unsafe_convert(VERef{T}, x)

## broadcast sometimes passes a ref(type), resulting in a GPU-incompatible DataType box.
## avoid that by using a special kind of ref that knows about the boxed type.
#struct VERefType{T} <: Ref{DataType} end
#Base.getindex(r::VERefType{T}) where T = T
#Adapt.adapt_structure(to::Adaptor, r::Base.RefValue{<:Union{DataType,Type}}) = VERefType{r[]}()

"""
    vedaconvert(x)

This function is called for every argument to be passed to a kernel, allowing it to be
converted to a device-friendly format. By default, the function does nothing and returns the
input object `x` as-is.

Do not add methods to this function, but instead extend the underlying Adapt.jl package and
register methods for the the `VectorEngine.Adaptor` type.
"""
vedaconvert(arg) = adapt(Adaptor(), arg)


###################################

## abstract kernel functionality

abstract type AbstractKernel{F,TT} end


struct HostKernel{F,TT} <: AbstractKernel{F,TT}
    #ctx::VEContext
    mod::VEModule
    fun::VEFunction
end

"""
    (::HostKernel)(args...; kwargs...)
    (::DeviceKernel)(args...; kwargs...)

Low-level interface to call a compiled kernel, passing GPU-compatible arguments in `args`.
For a higher-level interface, use [`@veda`](@ref).

The following keyword arguments are supported:
- `stream` (defaults to the default stream)
"""
AbstractKernel

@generated function call(kernel::AbstractKernel{F,TT}, args...; call_kwargs...) where {F,TT}
    sig = Base.signature_type(F, TT)
    args = (:F, (:( args[$i] ) for i in 1:length(args))...)

    # filter out ghost arguments that shouldn't be passed
    #predicate = dt -> isghosttype(dt) || Core.Compiler.isconstType(dt)
    #to_pass = map(!predicate, sig.parameters)
    to_pass = map(!isghosttype, sig.parameters)
    call_t =                  Type[x[1] for x in zip(sig.parameters,  to_pass) if x[2]]
    call_args = Union{Expr,Symbol}[x[1] for x in zip(args, to_pass)            if x[2]]
    @debug("call_t=$call_t")
    @debug("call_args=$call_args")
    # replace non-isbits arguments (they should be unused, or compilation would have failed)
    # alternatively, allow `launch` with non-isbits arguments.
    # make sure the type is none of those passed on stack by VE.
    for (i,dt) in enumerate(call_t)
        if !isbitstype(dt) && !isstructtype(dt) && !(dt <: Base.RefValue)
            @debug("!isbitstype detected: argument $i $dt")
            call_t[i] = Ptr{Any}
            call_args[i] = :C_NULL
        end
    end

    # finalize types
    call_tt = Base.to_tuple_type(call_t)

    quote
        Base.@_inline_meta

        err, veargs = vecall(kernel, $call_tt, $(call_args...); call_kwargs...)
        return veargs
    end
end

using LLVM, LLVM.Interop # for the correct definition of isghosttype

struct llvm_Optional{T}
    value::T
    hasVal::Bool
end

function llvm_VPIntrinsic_isVPIntrinsic(ID)
    ccall((:_ZN4llvm11VPIntrinsic13isVPIntrinsicEj, LLVM.libllvm), Bool, (Cuint,), ID)
end

function llvm_VPIntrinsic_getFunctionalOpcodeForVP(ID)
    ccall((:_ZN4llvm11VPIntrinsic24getFunctionalOpcodeForVPEj, LLVM.libllvm), llvm_Optional{Cuint}, (Cuint,), ID)
end

function llvm_Instruction_setFast(this, B)
    ccall((:_ZN4llvm11Instruction7setFastEb, LLVM.libllvm), Cvoid, (LLVM.API.LLVMValueRef, Bool), this, B)
end

# from llvm/include/llvm/IR/Instruction.def
const map_to_llvmopcode = map(op -> (@eval LLVM.API.$(Symbol(:LLVM, op))), [
    # TERM_INST
    :Ret, :Br, :Switch, :IndirectBr, :Invoke, :Resume, :Unreachable, :CleanupRet, :CatchRet, :CatchSwitch, :CallBr,
    # UNARY_INST
    :FNeg,
    # BINARY_INST
    :Add, :FAdd, :Sub, :FSub, :Mul, :FMul, :UDiv, :SDiv, :FDiv, :URem, :SRem, :FRem, :Shl, :LShr, :AShr, :And, :Or, :Xor,
    # MEMORY_INST
    :Alloca, :Load, :Store, :GetElementPtr, :Fence, :AtomicCmpXchg, :AtomicRMW,
    # CAST_INST
    :Trunc, :ZExt, :SExt, :FPToUI, :FPToSI, :UIToFP, :SIToFP, :FPTrunc, :FPExt, :PtrToInt, :IntToPtr, :BitCast, :AddrSpaceCast,
    # FUNCLETPAD_INST
    :CleanupPad, :CatchPad,
    # OTHER_INST
    :ICmp, :FCmp, :PHI, :Call, :Select, :UserOp1, :UserOp2, :VAArg, :ExtractElement, :InsertElement, :ShuffleVector, :ExtractValue, :InsertValue, :LandingPad, :Freeze,
])

function is_fp_math_operator(inst::LLVM.Instruction)
    op = opcode(inst)
    if LLVM.API.LLVMIsAIntrinsicInst(inst) != C_NULL
        id = LLVM.API.LLVMGetIntrinsicID(called_value(inst)::LLVM.Function)
        if llvm_VPIntrinsic_isVPIntrinsic(id)
            op_opt = llvm_VPIntrinsic_getFunctionalOpcodeForVP(id)
            op = (op_opt.hasVal ? map_to_llvmopcode[op_opt.value] : LLVM.API.LLVMCall)
        end
    end

    if op in [LLVM.API.LLVMFNeg, LLVM.API.LLVMFAdd, LLVM.API.LLVMFSub, LLVM.API.LLVMFMul, LLVM.API.LLVMFDiv, LLVM.API.LLVMFRem, LLVM.API.LLVMFCmp]
        return true
    elseif op in [LLVM.API.LLVMPHI, LLVM.API.LLVMSelect, LLVM.API.LLVMCall]
        ty = LLVM.llvmtype(inst)
        while ty isa LLVM.ArrayType
            ty = eltype(ty)
        end
        if ty isa LLVM.VectorType
            ty = eltype(ty)
        end
        return (ty isa LLVM.FloatingPointType)
    else
        return false
    end
end

function force_fast_math!(mod::LLVM.Module)
    changed = false
    for f in functions(mod), bb in blocks(f), inst in instructions(bb)
        if is_fp_math_operator(inst)
            llvm_Instruction_setFast(inst, true)
            changed = true
        end
    end
    return changed
end

function replace_vector_math_calls!(mod::LLVM.Module)
    targets = (
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "log", "log10", "exp", "exp10", "exp2", "expm1",
        "pow", "sqrt", "cbrt", "lgamma", "tgamma", "erf", "erfc",
    )
    targets_re = Regex("^x((?:$(join(targets, "|")))f?)(?:_.*)?_v(256|512)_N_(.+)\$")

    funcs = functions(mod)
    ctx = LLVM.context(mod)
    changed = false
    for f in funcs, bb in blocks(f), inst in instructions(bb)
        if !(inst isa LLVM.CallInst)
            continue
        end
        original_func = called_value(inst)
        original_name = LLVM.name(original_func)
        m = match(targets_re, original_name)
        if m === nothing
            continue
        end
        base_name = m[1]
        if base_name == "pow" || base_name == "powf"
            suffix = (base_name == "powf") ? "f" : ""
            if m[3] == "vl0"  # pow(vector, scalar)
                base_name = "highreso_pows$suffix"
            elseif m[3] == "l0v"  # pow(scalar, vector)
                base_name = "highreso_spow$suffix"
            else  # pow(vector, vector)
                base_name = "highreso_pow$suffix"
            end
        end
        replacement_name = (m[2] == "512") ? "__packed_vec_$base_name" : "__vec_$base_name"
        replacement_func = if haskey(funcs, replacement_name)
            funcs[replacement_name]
        else
            fty = eltype(llvmtype(original_func)::LLVM.PointerType)::LLVM.FunctionType
            LLVM.Function(mod, replacement_name, fty)
        end
        replace_uses!(original_func, replacement_func)
        callconv!(inst, LLVM.API.LLVMFastCallConv)
        changed = true
    end
    for abs_name in ("xfabs_v256_N_v", "xfabsf_v256_N_v", "xfabsf_v512_N_v")
        if haskey(funcs, abs_name)
            abs_func = funcs[abs_name]
            push!(function_attributes(abs_func), EnumAttribute("alwaysinline"; ctx))
            changed = true
        end
    end
    return changed
end

function replace_vector_selections_with_intrinsics!(mod::LLVM.Module)
    intrinsic_table = Dict(
        "xfminf_v512_N_vv" => "llvm.vp.minnum.v512f32",
        "xfminf_v256_N_vv" => "llvm.vp.minnum.v256f32",
        "xfmin_v256_N_vv" => "llvm.vp.minnum.v256f64",
        "xfmaxf_v512_N_vv" => "llvm.vp.maxnum.v512f32",
        "xfmaxf_v256_N_vv" => "llvm.vp.maxnum.v256f32",
        "xfmax_v256_N_vv" => "llvm.vp.maxnum.v256f64",
    )
    funcs = functions(mod)
    changed = false
    for f in funcs, bb in blocks(f), inst in collect(instructions(bb))
        if !(inst isa LLVM.CallInst)
            continue
        end
        original_func = called_value(inst)
        original_name = LLVM.name(original_func)
        if !haskey(intrinsic_table, original_name)
            continue
        end
        a, b = operands(inst)
        is_vp = inst -> inst isa LLVM.CallInst && startswith(LLVM.name(called_value(inst)), "llvm.vp.")
        vp_inst = is_vp(a) ? a : is_vp(b) ? b : continue
        mask, avl = operands(vp_inst)[end-2:end]
        intrinsic_name = intrinsic_table[original_name]
        intrinsic_func = if haskey(funcs, intrinsic_name)
            funcs[intrinsic_name]
        else
            param_types = llvmtype.([a, b, mask, avl])
            LLVM.Function(mod, intrinsic_name, LLVM.FunctionType(llvmtype(inst), param_types))
        end
        LLVM.Builder(LLVM.context(mod)) do builder
            position!(builder, inst)
            args = [a, b, mask, avl]
            new_inst = call!(builder, intrinsic_func, args)
            replace_uses!(inst, new_inst)
            unsafe_delete!(bb, inst)
        end
        changed = true
    end
    return changed
end

function to_constant_array(cdv::LLVM.ConstantDataVector)
    n = size(llvmtype(cdv))
    a = Array{LLVM.Value}(undef, n)
    for i in 1:n
        @inbounds a[i] = LLVM.Value(LLVM.API.LLVMGetElementAsConstant(cdv, i-1))
    end
    return a
end

function to_int_array(cdv::LLVM.ConstantDataVector)
    return convert.(Int, to_constant_array(cdv))
end

const SplatInst = Union{LLVM.ShuffleVectorInst, LLVM.ConstantDataVector}
function unsplat(sv::LLVM.ShuffleVectorInst)
    v1::LLVM.InsertElementInst, v2::LLVM.PoisonValue = operands(sv)
    val::LLVM.PoisonValue, elt, idx::LLVM.ConstantInt = operands(v1)
    if convert(Int, idx) != 0
        throw(ArgumentError("unsplat: expected index 0"))
    end
    return elt
end
function unsplat(cdv::LLVM.ConstantDataVector)
    constants = to_constant_array(cdv)
    integers = convert.(Int, constants)
    if any(integers .!= integers[1])
        throw(ArgumentError("unsplat: expected all elements to be equal"))
    end
    return constants[1]
end

macro swap_if_reversed(expr)
    if !Meta.isexpr(expr, :tuple) || length(expr.args) != 2 || !Meta.isexpr(expr.args[1], :(::)) || !Meta.isexpr(expr.args[2], :(::))
        throw(ArgumentError("swap_if_reversed expects a tuple of two typed expressions"))
    end
    v1, t1 = esc.(expr.args[1].args)
    v2, t2 = esc.(expr.args[2].args)
    return quote
        if $v1 isa $t2 && $v2 isa $t1
            $v1, $v2 = $v2, $v1
        end
        $v1::$t1, $v2::$t2
    end
end

function replace_gather_scatter_with_strided_access!(mod::LLVM.Module)
    funcs = functions(mod)
    changed = false
    for f in funcs, bb in blocks(f), inst in collect(instructions(bb))
        try
            inst::LLVM.CallInst
            m = match(r"llvm\.vp\.(gather|scatter)\.(v[^.]+)\.v\d+([^.]+)", LLVM.name(called_value(inst)))
            if m === nothing
                continue
            end
            original_op_str, vec_ty_str, ptr_ty_str = m.captures
            op_str = (original_op_str == "gather" ? "load" : "store")
            if op_str == "load"
                ptrs, mask, avl = operands(inst)
            else  # store
                value, ptrs, mask, avl = operands(inst)
            end
            ptrs::LLVM.GetElementPtrInst
            base_ptr, vector_indices = operands(ptrs)
            vector_indices::LLVM.CallInst
            if startswith(LLVM.name(called_value(vector_indices)), "llvm.vp.mul.")
                vpmul = vector_indices
                index1 = nothing
            elseif startswith(LLVM.name(called_value(vector_indices)), "llvm.vp.add.")
                vpadd_a, vpadd_b, vpadd_mask, vpadd_avl = operands(vector_indices)
                @swap_if_reversed vpadd_a::LLVM.CallInst, vpadd_b::SplatInst
                if !startswith(LLVM.name(called_value(vpadd_a)), "llvm.vp.mul.") || vpadd_mask != mask || vpadd_avl != avl
                    continue
                end
                vpmul = vpadd_a
                index1 = unsplat(vpadd_b)
            else
                continue
            end
            vpmul_a, vpmul_b, vpmul_mask, vpmul_avl = operands(vpmul)
            @swap_if_reversed vpmul_a::LLVM.AddInst, vpmul_b::SplatInst
            if vpmul_mask != mask || vpmul_avl != avl
                continue
            end
            add_a, add_b = operands(vpmul_a)
            @swap_if_reversed add_a::SplatInst, add_b::LLVM.ConstantDataVector
            if to_int_array(add_b) != [0:255;]
                continue
            end
            index2 = unsplat(add_a)
            stride = unsplat(vpmul_b)

            strided_name = "llvm.experimental.vp.strided.$(op_str).$(vec_ty_str).$(ptr_ty_str).$(llvmtype(stride))"
            strided_func = if haskey(funcs, strided_name)
                funcs[strided_name]
            else
                param_types = if op_str == "load"
                    llvmtype.([base_ptr, stride, mask, avl])
                else
                    llvmtype.([value, base_ptr, stride, mask, avl])
                end
                LLVM.Function(mod, strided_name, LLVM.FunctionType(llvmtype(inst), param_types))
            end
            LLVM.Builder(LLVM.context(mod)) do builder
                position!(builder, inst)
                col_index = mul!(builder, index2, stride)
                base_index = (index1 === nothing) ? col_index : add!(builder, index1, col_index)
                base = inbounds_gep!(builder, base_ptr, [base_index])
                stride_bytes = mul!(builder, stride, LLVM.ConstantInt(llvmtype(stride), sizeof(datalayout(mod), llvmeltype(base_ptr))))
                args = (op_str == "load") ? [base, stride_bytes, mask, avl] : [value, base, stride_bytes, mask, avl]
                new_inst = call!(builder, strided_func, args)
                replace_uses!(inst, new_inst)
                unsafe_delete!(bb, inst)
            end
            changed = true
        catch e
            if e isa TypeError || e isa BoundsError || e isa ArgumentError
                continue
            else
                rethrow(e)
            end
        end
    end
    return changed
end

function dfs_phi!(inst::LLVM.Instruction, visited::Set{LLVM.Instruction})
    for u in uses(inst)
        inst2 = user(u)
        if inst2 in visited
            return
        end
        push!(visited, inst2)
        if inst2 isa LLVM.PHIInst
            dfs_phi!(inst2, visited)
        end
    end
end

function recursive_users(inst::LLVM.Instruction)
    visited = Set{LLVM.Instruction}()
    dfs_phi!(inst, visited)
    return visited
end

function optimize_reduction_loops!(mod::LLVM.Module)
    funcs = functions(mod)
    changed = false
    for f in funcs, bb in blocks(f), inst in collect(instructions(bb))
        try
            inst::LLVM.CallInst
            reduce_func = called_value(inst)
            m = match(r"llvm\.vector\.reduce\.(add|mul|fadd|fmul)\..+", LLVM.name(reduce_func))
            if m === nothing
                continue
            end
            op_str, = m.captures
            is_float = startswith(op_str, "f")
            op_kind = endswith(op_str, "add") ? :add : :mul
            is_init_constant = constant -> if is_float
                constant isa LLVM.ConstantFP || return false
                return convert(Float64, constant) == (op_kind == :add ? 0.0 : 1.0)
            else
                constant isa LLVM.ConstantInt || return false
                return convert(Int, constant) == (op_kind == :add ? 0 : 1)
            end
            if is_float
                reduce_start, reduce_a = operands(inst)
                is_init_constant(reduce_start) || continue
            else
                reduce_a, = operands(inst)
            end
            vec_ty = llvmtype(reduce_a)
            users = recursive_users(inst)
            phi_users = filter(x -> x isa LLVM.PHIInst, users)
            nonphi_users = setdiff(users, phi_users)
            ie, = filter(nonphi_users) do user
                user isa LLVM.InsertElementInst || return false
                llvmtype(user) == vec_ty || return false
                val, elt, idx = operands(user)
                elt isa LLVM.PHIInst || return false
                idx isa LLVM.ConstantInt || return false
                op_kind == :add && val isa LLVM.ConstantAggregateZero && return true
                a = if val isa LLVM.ConstantDataVector
                    to_constant_array(val)
                elseif val isa LLVM.ConstantVector
                    collect(operands(val))
                else
                    return false
                end
                deleteat!(a, convert(Int, idx) + 1)
                all(x -> x == a[1], a) || return false
                return is_init_constant(a[1])
            end
            init_insts = Set(Iterators.flatten(operands(x) for x in phi_users))
            setdiff!(init_insts, users)
            delete!(init_insts, inst)
            init_inst, = init_insts
            end_insts = setdiff(nonphi_users, (ie,))
            if any(x -> !isdisjoint(operands(x), end_insts), users)
                continue
            end
            LLVM.Builder(LLVM.context(mod)) do builder
                if init_inst isa LLVM.Instruction
                    position!(builder, terminator(LLVM.parent(init_inst)))
                else
                    position!(builder, terminator(entry(f)))
                end
                val, elt, idx = operands(ie)
                new_ie = insert_element!(builder, val, init_inst, idx)
                scalar_to_vector = Dict(inst => reduce_a, init_inst => new_ie)
                for phi in phi_users
                    position!(builder, phi)
                    new_phi = phi!(builder, vec_ty, "$(LLVM.name(phi)).vec")
                    scalar_to_vector[phi] = new_phi
                end
                for phi in phi_users
                    new_phi = scalar_to_vector[phi]
                    append!(LLVM.incoming(new_phi), [(scalar_to_vector[u], b) for (u, b) in LLVM.incoming(phi)])
                end
                replace_uses!(ie, scalar_to_vector[elt])
                for end_inst in end_insts
                    for old_operand in operands(end_inst)
                        if haskey(scalar_to_vector, old_operand)
                            position!(builder, old_operand)
                            new_reduce_call = call!(builder, reduce_func, [
                                (is_float ? [reduce_start] : [])...,
                                scalar_to_vector[old_operand]])
                            callconv!(new_reduce_call, callconv(inst))
                            replace_uses!(old_operand, new_reduce_call)
                        end
                    end
                end
            end
            changed = true
        catch e
            if e isa TypeError || e isa BoundsError || e isa ArgumentError
                continue
            else
                rethrow(e)
            end
        end
    end
    return changed
end

function fast_loop_vectorize!(pm::LLVM.PassManager)
    rv_loop_vectorize!(pm)
    loop_load_elimination!(pm)
    instruction_combining!(pm)
    cfgsimplification!(pm;
        forward_switch_cond_to_phi=true,
        convert_switch_to_lookup_table=true,
        need_canonical_loop=true,
        hoist_common_insts=true)
    dce!(pm)
    add!(pm, LLVM.ModulePass("ReplaceVectorMathCalls", replace_vector_math_calls!))
    add!(pm, LLVM.ModulePass("ReplaceVectorSelectionsWithIntrinsics", replace_vector_selections_with_intrinsics!))
    add!(pm, LLVM.ModulePass("ReplaceGatherScatterWithStridedAccess", replace_gather_scatter_with_strided_access!))
    add!(pm, LLVM.ModulePass("OptimizeReductionLoops", optimize_reduction_loops!))
    add!(pm, LLVM.ModulePass("ForceFastMath", force_fast_math!))
end

"""
    vefunction(f, tt=Tuple{}; kwargs...)

Low-level interface to compile a function invocation for the currently-active GPU, returning
a callable kernel object.

The following keyword arguments are supported:
- `name`: overrides the name that the kernel will have in the generated code
- `global_hooks`: specifies maps from global variable name to initializer hook

The output of this function is automatically cached, i.e. you can simply call `vefunction`
in a hot path without degrading performance. New code will be generated automatically, when
function definitions change, or when different types or keyword arguments are provided.
"""
function vefunction(f::Core.Function, tt::Type=Tuple{}; name=nothing, device=deviceid(VEDA.device()),
                    global_hooks=NamedTuple(), kernel=true, kwargs...)
    source = FunctionSpec(f, tt, kernel, name)
    cache = get!(()->Dict{UInt,Any}(), vefunction_cache, device)
    #isa = default_isa(device)
    target = VECompilerTarget()
    params = VECompilerParams(device, global_hooks, fast_loop_vectorize!)
    job = CompilerJob(target, source, params)
    GPUCompiler.cached_compilation(cache, job, vefunction_compile, vefunction_link)::HostKernel{f,tt}
end

const vefunction_cache = Dict{UInt,Dict{UInt,Any}}()

function vefunction_compile(@nospecialize(job::CompilerJob))
    # compile
    method_instance, mi_meta = GPUCompiler.emit_julia(job)
    ir, ir_meta = GPUCompiler.emit_llvm(job, method_instance; ctx=JuliaContext())
    kernel = ir_meta.entry
    if haskey(ENV, "JULIA_VE_IR") && ENV["JULIA_VE_IR"] == "1"
        @show ir
    end

    obj, obj_meta = GPUCompiler.emit_asm(job, ir; format=LLVM.API.LLVMObjectFile)

    # find undefined globals and calculate sizes
    globals = map(gbl->Symbol(LLVM.name(gbl))=>llvmsize(eltype(llvmtype(gbl))),
                  filter(x->isextinit(x), collect(LLVM.globals(ir))))
    entry = LLVM.name(kernel)
    dispose(ir)

    return (;obj, entry, globals)
end

function vefunction_link(@nospecialize(job::CompilerJob), compiled)
    device = job.params.device
    global_hooks = job.params.global_hooks
    obj, entry, globals = compiled.obj, compiled.entry, compiled.globals

    # create executable and kernel
    obj = codeunits(obj)
    mod = VEModule(obj)
    fun = VEFunction(mod, entry)
    kernel = HostKernel{job.source.f,job.source.tt}(mod, fun)

    # initialize globals from hooks
    for gname in first.(globals)
        hook = nothing
        if haskey(default_global_hooks, gname)
            hook = default_global_hooks[gname]
        elseif haskey(global_hooks, gname)
            hook = global_hooks[gname]
        end
        if hook !== nothing
            @debug "Initializing global $gname"
            gbl = get_global(exe, gname)
            hook(gbl, mod, device)
        else
            @debug "Uninitialized global $gname"
            continue
        end
    end

    return kernel
end

function (kernel::HostKernel)(args...; kwargs...)
    call(kernel, map(vedaconvert, args)...; kwargs...)
end

@inline function vecall(kernel::HostKernel, tt, args...; kwargs...)
    err, veargs = VEDA.vecall(kernel.fun, tt, args...; kwargs...)
end
