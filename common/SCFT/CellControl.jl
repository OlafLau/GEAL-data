struct MinimumCellCycles{C}
    native_control::C
    minimum::Int
end

function JP.IterationControl.update!(c::MinimumCellCycles,model,verbosity,n)
    native=JP.IterationControl.update!(c.native_control,model,verbosity,n)
    (done=model.updater.n>=c.minimum && JP.IterationControl.done(c.native_control,native),native_state=native)
end

function JP.IterationControl.update!(c::MinimumCellCycles,model,verbosity,n,state)
    native=JP.IterationControl.update!(c.native_control,model,verbosity,n,state.native_state)
    (done=model.updater.n>=c.minimum && JP.IterationControl.done(c.native_control,native),native_state=native)
end

JP.IterationControl.done(::MinimumCellCycles,state)=state.done
JP.IterationControl.needs_loss(::Type{<:MinimumCellCycles})=true
function JP.IterationControl.takedown(c::MinimumCellCycles,verbosity,state)
    native=merge(state.native_state,(done=state.done,))
    result=JP.IterationControl.takedown(c.native_control,verbosity,native)
    merge(state,(log=get(result,:log,""),))
end
JP.status(c::MinimumCellCycles,loss,maxtol,dangertol)=JP.status(c.native_control,loss,maxtol,dangertol)
