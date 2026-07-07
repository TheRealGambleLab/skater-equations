### SKaTER State Assemble ###
# Assembles the solutions to SKaTER state equations

### Initialize
import re
import numpy as np

from pathlib import Path
from copy import deepcopy

from .parse import StateID
from .substitute import probSub, funSub, funSubSteadyState

### Integration
class FunComp: #function component
	def __init__(self, tau:int, coef:list, v:int, conn:list[bool], pseudoCheck:bool = False):
		if conn[2]: #then differential equation
			self.order = 1
		else: #direct integration
			self.order = 0
		self.tau = tau # relevant time interval (min is 0). Coordinates for prob can be calculated from this too.
		self.coef = coef #list of coefficient v
		self.v = [v] #coordinates of integration lambda (StateID.Veye)
		self.conn = conn #Logic check for [entering dr, exiting dr, exiting V]
		self.pseudoCheck = pseudoCheck # this state is a pseudo-state. It should use tau for substitutions. Entering probabilities are delta = critTau (self.tau - 1) - tau. Time used is t-tau. 
	def pseudoSetup(self,pseudoVIconvert:list):
		# a quick function to convert the pseudo v into real v (important for VI)
		self.convertVI = pseudoVIconvert
	def integrate(self, coef:int, v:int, conn:list[bool]):
		# dy = -v y + f(x)
		if not conn[2]: #direct integration (v = 0)
			self.order = 0
		self.coef.append(coef) #append coefficients (actual lambda)
		self.v.append(v) #coordinates for the integration lambda in StateID.Veye
		self.conn = conn #Logic check for [entering dr, exiting dr, exiting V]. Update with new integrated state.
		return self

def StateIntegrate(dr_list:list[list],Vmat:np.ndarray,Veye:list[list[int]])->list[list[FunComp]]:
	# Function that assembles integrated forms of all states
	n_N = len(Veye) # calculate total number of states

	StateFun = [ [] for _ in range(n_N)] # create list of empty lists
	StateFun[0].append(FunComp(0,[],0,[True,True,False])) #dr(t) entering N1
	# Assemble Function for remaining states
	dr_list_t = np.ndarray.tolist(np.transpose(np.array(dr_list)))
	stateConnectionCheck = [[x in dr_list_t[1],x in dr_list_t[0],len(Veye[x])>0] for x in range(n_N) ]
	Vmat_t = np.transpose(Vmat)
	for i in range(n_N):
		# Find exiting DR
		if stateConnectionCheck[i][1]:
			x = dr_list_t[0].index(i)
			StateFun[i].append(FunComp(dr_list_t[2][x],[],i,stateConnectionCheck[i]))
		# Find entering DR
		if stateConnectionCheck[i][0]:
			x = dr_list_t[1].index(i)
			StateFun[i].append(FunComp(dr_list_t[2][x],[],i,stateConnectionCheck[i]))
		# Find entering splicing/clevage
		for j in np.nonzero(Vmat_t[i])[0]:
			# loop through all elements and integrate
			tempState = deepcopy(StateFun[j]) 
			for k in tempState:
				StateFun[i].append(k.integrate(Vmat_t[i,j],i,stateConnectionCheck[i]))
	return StateFun

def pseudoStateIntegrate(pseudoExt:list,pMat:np.ndarray,pVeye:list[list[int]]) -> list[list[FunComp]]:
	# Function that assembles integrated forms of all pseudo-states
	n_P = len(pseudoExt) # calculate total number of pseudo-states

	# Get correct pseudoState VI
	pVconvert = [] # list of true Veye indexed by pseudo-state number.
	for i in range(n_P):
		pVconvert.append(pseudoExt[i][0]) # lambdas for pseudo-states are the same as the state entering it.
	# It might be better to save pVconvert instead of passing it to FunComp.

	# Integrate pseudo-states
	pseudoFun = [ [] for _ in range(n_P)] # create list of empty lists
	for i in range(n_P):
		# Get extension information
		pseudoFun[i].append(FunComp(pseudoExt[i][2],[],i,[True,True,len(pVeye[i])>0],True)) #entering (use tau)
		pseudoFun[i][-1].pseudoSetup(pVconvert) #give FunComp the pseudoConversion
		pseudoFun[i].append(FunComp(pseudoExt[i][2],[],i,[True,True,len(pVeye[i])>0],False)) #exit (use critTau)
		pseudoFun[i][-1].pseudoSetup(pVconvert)
		# Find entering splicing/clevage
		for j in np.nonzero(np.transpose(pMat)[i])[0]:
			tempState = deepcopy(pseudoFun[j]) 
			for k in tempState:
				pseudoFun[i].append(k.integrate(pMat[j,i],i,[True,True,len(pVeye[i])>0]))
	return pseudoFun

### Probabilities
def JumpProb(StateProb:list[list[list[int]]],Vmat:np.ndarray,jumpPath:list[int]) -> None:
	for i in np.nonzero(Vmat[jumpPath[-1]])[0]: # loop through all possible connections from most recent position
		temp = deepcopy(jumpPath)
		temp.append(i) #add new state to JumpPath
		StateProb[i].append(temp) #add JumpPath to new descendent state
		JumpProb(StateProb,Vmat,temp) # find connections from new state
	#return StateProb

def StateProbability(Vmat:np.ndarray,Veye:list[list[int]]) -> list[list[list[int]]]:
	n_N = len(Veye)
	StateProb:list[list[list[int]]] = [ [] for _ in range(n_N)] #probability of exiting state
	# Only need to calculate probabilities for states that can exit by extension
	#for i in np.ndarray.tolist(np.transpose(drList))[0]:
	for i in range(n_N):
		# By definition, there are no duplicates by extension
		JumpPath = [i]
		JumpProb(StateProb,Vmat,JumpPath)
	return StateProb

### Printing Functions
def state2string(stateID:StateID,StateFun:list[list[FunComp]],StateProb:list[list[list[int]]]) -> tuple[list[str],list[str],list[str],dict[tuple[int,int],str],list[str],dict[tuple[int,int],str],list[str],list[list[str]]]:
	""" A function to turn probability paths and integrated forms into abstract output strings. """
	zeroErrors = []
	n_N = len(stateID.eventKey)

	### PARSE PROBABILITIES ###
	DRAbs = {(0,0): '1'} # save the actual number for the abstract record.
	DR_dictionary = {(0,0) : 'DR[0]'} 

	DR_list = ['']*n_N
	DR_list[0] = '1' # probability of entering state 0 is 1
	for i in range(len(stateID.dr)): #only probabilities that are exited by extension are needed for calculations
		# Note: this will cause problems if trying to find coverage downstream of final ...e using pseudo-states because won't have probabilities. 
		s = stateID.dr[i][0] #get current state (state exiting)
		s2 = stateID.dr[i][1] # get state entering
		tau = stateID.dr[i][2] #get current tau
		
		# Probability of entering S and remaining in S.
		if len(DR_list[s]) > 0: # state is accessible by extension
			probAbs = f'DR[({s},{stateID.tau2crit[tau-1]})]'
			probList = f'DR[{s}]'

			# Probability of remaining in state
			if len(stateID.Veye[s])>0: #check if possible to leave the state
				probAbs += f'*P({s})'
				probList += f'*{probSub([s],stateID.Veye,stateID.Vmat,tau)}'

			probAbs += ' + '
			probList += ' + '
		else: # the state is only accessible by splicing/clevage. 
			probAbs = ''
			probList = ''

		# Probability of entering S by splicing
		if len(StateProb[s])>0: # check if there are entering jumps
			for x in StateProb[s]: #loop through all jump paths that enter the state S. 
				if len(DR_list[x[0]]) > 0:
				#if (x[0],StateID.tau2crit[tau-1]) in DRString.keys(): #check if entering state exists
					probList += f'DR[{x[0]}]*{probSub(x,stateID.Veye,stateID.Vmat,tau)} + '

		
		DR_list[s2] = (f'({probList[:-3]})')
		DR_dictionary[(s,stateID.tau2crit[tau])] = f'-DR[{s2}]'
		DR_dictionary[(s2,stateID.tau2crit[tau])] = f'DR[{s2}]'

		DRAbs[(s,stateID.tau2crit[tau])] = f'-({probAbs[:-3]})'
		DRAbs[(stateID.dr[i][1],stateID.tau2crit[tau])] = f'({probAbs[:-3]})'

	### PARSE FUNCTIONS ###
	Nabs = ['']*n_N # abstract forms of functions (DR[i,j]*f_1,0(t,...)) for documentation
	Nsub = ['']*n_N # substituted form of functions
	Nsteady = ['']*n_N # steady state functions Ni()
	Nchecks = [[]]*n_N
	for i in range(n_N):
		FunAbs = ''
		FunSub = ''
		FunSteady = ''
		tempChecks = []
		for x in StateFun[i]:
			# Calculate coefficients
			"if DRString[(x.v[0],StateID.tau2crit[x.tau])] != '-':"
			if len(DR_dictionary[(x.v[0],stateID.tau2crit[x.tau])]) > 1: # if DR[i,j] != '' or '-'
				coefs = '*' # we have DR(i,j) * v1 *...
			else: # DR(i,j) = '-' or ''
				coefs = '' # don't add the * to avoid -*v1 or *v1
			coefSub = '*'
			for j in x.coef: # loop through and add all coefficients.
				coefs += f'v[{j}]*'
				coefSub += f'v[{j}]*'
			
			# Append DR[i,j]*coefs*F(...) to abstract functions
			FunAbs += f'DR[({x.v[0]},{stateID.tau2crit[x.tau]})]{coefs}F({x.order},{stateID.tau2crit[x.tau]},{x.v}) + '
			temp = funSub(x,stateID.tau2crit)
			FunSub += DR_dictionary[(x.v[0],stateID.tau2crit[x.tau])] + coefSub + temp[0] +' + '
			zeroErrors += temp[1]
			tempChecks += temp[2]

			# Steady State
			# x.conn is a logic check for [entering dr, exiting dr, exiting V]
			if x.conn[0] or x.conn[1] or x.conn[2]: # check if the state has an exit (i.e. not mature mRNA)
				# Steady state functions only care about entering function components.
				if len(DR_dictionary[(x.v[0],stateID.tau2crit[x.tau])]) == 0:
					temp = funSubSteadyState(x,stateID.tau2crit)
					FunSteady += coefs+temp[0]+' + '
					zeroErrors += temp[1]
				else:
					if DR_dictionary[(x.v[0],stateID.tau2crit[x.tau])][0] != '-':
						temp = funSubSteadyState(x,stateID.tau2crit)
						FunSteady += DR_dictionary[(x.v[0],stateID.tau2crit[x.tau])]+coefs+temp[0]+' + '
						zeroErrors += temp[1]

		# Update states
		Nabs[i] += FunAbs[:-3] # add abstract function
		Nsub[i] += FunSub[:-3]
		if len(FunSteady) > 1: # check to make sure FunSteady was used. This will avoid an improper index error.
			Nsteady[i] += FunSteady[:-3]
		Nchecks[i] = [*set(tempChecks)]
		Nchecks[i].sort()
	return Nsub,Nsteady,Nabs,DR_dictionary,DR_list,DRAbs,zeroErrors,Nchecks

def pseudo2string(stateID:StateID,pseudoFun:list[list[FunComp]],stateProb:list[list[list[int]]],DR_dictionary:dict[tuple[int,int],str]) -> tuple[list[str],list[str],list[str],list[list[str]]]:
	""" A function to find rolled out forms of pseudo-states"""
	zeroErrors = []
	n_P = len(stateID.pseudoEvents)
	
	### PROBABILITY JUMPS ###
	pseudoProb = [ [] for _ in range(n_P)] # list of probability paths connecting pseudo-states to each other.
	for i in range(n_P): # all pseudo-states have exit probabilities
		JumpProb(pseudoProb,stateID.pMat,[i])
	
	### PARSE PROBABILITIES ###
	pseudoDR = {} # dictionary to hold probabilities like DRString for regular states
	for i in range(len(stateID.pseudoExt)):
		x = stateID.pseudoExt[i] # get current pseudo-state
		# x[0] - entering state
		# x[1] - exiting state
		# x[2] - exiting tau

		# Find probability extending into pre-pseudo-state and remain in it to reach the pseudo-state
		if (x[0],stateID.tau2crit[x[2]-1]) in DR_dictionary.keys(): # Check if parent (..n..) state can be entered by extension
			probStringEnter = DR_dictionary[(x[0],stateID.tau2crit[x[2]-1])] # probability of entering pre-pseudo-state

			if len(stateID.pVeye[i])>0: # check if possible to exit the pre-pseudo-state by splicing/cleavage
				if len(probStringEnter) == 0: # avoid leading *
					probStringEnter += probSub([x[0]],stateID.Veye,stateID.Vmat,stateID.tau2crit[x[2]-1],pseudoEnter=True)
				else:
					probStringEnter += f'*{probSub([x[0]],stateID.Veye,stateID.Vmat,stateID.tau2crit[x[2]-1],pseudoEnter=True)}'
			
			probStringEnter += ' + '
		else: # no need to multiply by probability of remaining in pre-pseudo-state
			probStringEnter = ''

		# Add probability of entering pre-pseudo-state by jump
		if len(stateProb[x[0]])>0: # check if there are entering jumps
			for y in stateProb[x[0]]: # loop through each probability path.
				if (y[0],stateID.tau2crit[x[2]-1]) in DR_dictionary.keys(): # check if entering state exists
					# If the state does not exist, then it has no mRNA immediately eligable to splice into the child state. mRNA that would move into the child state are captured in other multi-jump paths.
					if len(DR_dictionary[(y[0],stateID.tau2crit[x[2]-1])]) == 0:
						probStringEnter += f'{probSub(y,stateID.Veye,stateID.Vmat,stateID.tau2crit[x[2]-1],pseudoEnter = True)} + '
					else:
						probStringEnter += f'{DR_dictionary[(y[0],stateID.tau2crit[x[2]-1])]}*{probSub(y,stateID.Veye,stateID.Vmat,stateID.tau2crit[x[2]-1],pseudoEnter = True)} + '

		# Save to pseudoDR
		if len(probStringEnter) < 4:
			pseudoDR[(i,0)] = ''
		else:
			pseudoDR[(i,0)] = f'({probStringEnter[:-3]})'

		# Exiting Probabilities

		# Calculate probability of remaining in pseudo-state until exit
		probStringExit = pseudoDR[(i,0)] # probability of entering pseudo-state by extension

		if len(stateID.pVeye[i])>0: # check if possible to exit the state by splicing/clevage
			if len(probStringExit) == 0: # avoid leading *
				probStringExit += probSub([i],stateID.pVeye,stateID.pMat,stateID.tau2crit[x[2]],pseudoExit=True)
			else:
				probStringExit += f'*{probSub([i],stateID.pVeye,stateID.pMat,stateID.tau2crit[x[2]],pseudoExit=True)}'
		
		if len(probStringExit) > 0:
			probStringExit += ' + '
		
		# Add probability of entering pseudo-state by splicing
		if len(pseudoProb[i])>0: # check if there are entering jumps
			for y in pseudoProb[i]:
				# Note: don't need the same logic check here as all pseudo-states are have a pre-pseudo-state that connects with them by extension.
				if len(pseudoDR[(y[0],0)]) == 0:
					probStringExit += f'{probSub(y,stateID.pVeye,stateID.pMat,stateID.tau2crit[stateID.pseudoExt[y[0]][2]],pseudoExit = True)} + '
				else:
					probStringExit += f'{pseudoDR[(y[0],0)]}*{probSub(y,stateID.pVeye,stateID.pMat,stateID.tau2crit[stateID.pseudoExt[y[0]][2]],pseudoExit = True)} + '
		# save to pseudoDR
		if len(probStringExit) < 4:
			pseudoDR[(i,1)] = '-'
		else:
			pseudoDR[(i,1)] = f'-({probStringExit[:-3]})'

	### PARSE FUNCTIONS ###
	Psub = ['']*n_P # explicitly rolled out functions P(t,tau)
	Psteady = ['']*n_P # explicitly rolled out steady state function P(tau)
	Pchecks = [[]]*n_P
	for i in range(n_P):
		pString = ''
		pSteady = ''
		tempChecks = []
		for x in pseudoFun[i]:
			# Calculate coefficients
			if x.pseudoCheck: # entering
				localDR = pseudoDR[(x.v[0],0)]
			else: #exiting
				localDR = pseudoDR[(x.v[0],1)]
			
			if len(localDR) > 1: # if localDR != '' or '-'
				coefs = '*'
			else:
				coefs = '' # avoid -*v1 or *v1

			for j in x.coef: # loop through and multiply by all coefficients
				coefs += f'v[{j}]*'
			
			# Append all components
			temp = funSub(x,stateID.tau2crit,pseudo=True)
			pString += localDR+coefs+temp[0] + ' + '
			zeroErrors += temp[1]
			tempChecks += temp[2]

			# Steady State
			if x.conn[0] or x.conn[1] or x.conn[2]: # Check if the state has an exit (i.e. not mature mRNA)
				if len(localDR) == 0:
					assert x.pseudoCheck
					temp = funSubSteadyState(x,stateID.tau2crit,True)
					pSteady += coefs+temp[0]+' + '
					zeroErrors += temp[1]
				else:
					if x.pseudoCheck:
						assert localDR[0] != '-'
						temp = funSubSteadyState(x,stateID.tau2crit,True)
						pSteady += localDR+coefs+temp[0]+' + '
						zeroErrors += temp[1]

		# update states
		Psub[i] += f'(int(critTau[{stateID.tau2crit[stateID.pseudoExt[i][2]-1]}]<=tau<critTau[{stateID.tau2crit[stateID.pseudoExt[i][2]]}]))*({pString[:-3]})'
		# only add if FunSteady exists
		if len(pSteady) > 1:
			Psteady[i] += f'(int(critTau[{stateID.tau2crit[stateID.pseudoExt[i][2]-1]}]<=tau<critTau[{stateID.tau2crit[stateID.pseudoExt[i][2]]}]))*({pSteady[:-3]})'
		Pchecks[i] = [*set(tempChecks)]
		Pchecks[i].sort()
	return (Psub,Psteady,zeroErrors,Pchecks)

def term2string(stateID:StateID,stateFun:list[list[FunComp]],stateProb:list[list[list[int]]],DR_dictionary:dict[tuple[int,int],str]) -> tuple[list[str],list[str],list[str],list[list[str]]]:
	# Find terminal states
	n_X = len(stateID.terminal_states)
	# Get entrance
	terminalDR = {}
	state2tau = {}
	for i in range(n_X):
		s = stateID.terminal_states[i]
		# Find tau:
		# tau = -1
		for x in stateID.dr:
			if x[1] == s: tau = x[2]
				#if tau == -1: tau = x[2]
				#else: raise(TypeError('Multiple enterances'))
		state2tau[s] = tau
		# Get probability of entering pseudostate by extension
		probStringEnter = DR_dictionary[(s,stateID.tau2crit[tau])] # Probability of entering pre-pseudo-state
		probStringEnter += f'*{probSub([s],stateID.Veye,stateID.Vmat,stateID.tau2crit[tau],pseudoEnter=True)} + ' # Probability of remaining in pre-pseudostate until reach the pseudostate
		
		# Get probability of entering pseudostate by splicing
		if len(stateProb[s]) > 0:
			for y in stateProb[s]:
				if len(DR_dictionary[(y[0],stateID.tau2crit[tau])]) == 0:
					probStringEnter += f'{probSub(y,stateID.Veye,stateID.Vmat,stateID.tau2crit[tau],pseudoEnter=True)} + '
				else:
					probStringEnter += f'{DR_dictionary[(y[0],stateID.tau2crit[tau])]}*{probSub(y,stateID.Veye,stateID.Vmat,stateID.tau2crit[tau],pseudoEnter=True)} + '

		# Save terminalDR
		terminalDR[s] = f'({probStringEnter[:-3]})'

	### PARSE FUNCTION
	Xsub = ['']*n_X
	Xsteady = ['']*n_X
	Xchecks = [[]]*n_X
	zeroErrors = []
	for i in range(n_X):
		s = stateID.terminal_states[i]
		xString = ''
		xSteady = ''
		tempChecks = []
		for x in stateFun[s]:
			x.pseudoSetup(np.arange(len(stateID.eventKey)))
			x.pseudoCheck=True
			localDR = terminalDR[x.v[0]]
			coefs = '*'
			for j in x.coef: coefs += f'v[{j}]*'
			
			# Append all components
			temp = funSub(x,stateID.tau2crit,pseudo=True)
			xString += localDR+coefs+temp[0]+' + '
			zeroErrors += temp[1]
			tempChecks += temp[2]
			
			# Steady State
			temp = funSubSteadyState(x,stateID.tau2crit,pseudo=True)
			xSteady += localDR+coefs+temp[0]+' + '
			zeroErrors += temp[1]
		Xsub[i] += f'(int(critTau[{stateID.tau2crit[state2tau[s]]}]<=tau))*({xString[:-3]})'
		Xsteady[i] += f'(int(critTau[{stateID.tau2crit[state2tau[s]]}]<=tau))*({xSteady[:-3]})'
		Xchecks[i] = [*set(tempChecks)]
		Xchecks[i].sort()
	return (Xsub, Xsteady, zeroErrors, Xchecks)

def mRNAfraction2string(stateID:StateID,stateFun:list[list[FunComp]],DR_dictionary:dict[tuple[int,int],str]) -> tuple[list[str],list[str]]:
	Msub = []
	Mchecks = []
	for m in stateID.mRNA: # Loop through all mature mRNAs
		val = ''
		chk = []
		# Find states that enter m
		entering = []
		for x in stateID.Vlist:
			if x[1] == m:
				entering.append(x)
		# Calculate coverage for state
		for i in entering:
			for x in stateFun[i[0]]:
				coefs = f'*v[{i[2]}]*'
				for j in x.coef: # loop through and add all coefficients.
					coefs += f'v[{j}]*'
				if len(DR_dictionary[(x.v[0],stateID.tau2crit[x.tau])]) == 0:
						temp = funSubSteadyState(x,stateID.tau2crit,forM=True)
						val += coefs+temp[0]+' + '
						chk += temp[1]
				else:
					if DR_dictionary[(x.v[0],stateID.tau2crit[x.tau])][0] != '-':
						temp = funSubSteadyState(x,stateID.tau2crit,forM=True)
						val += DR_dictionary[(x.v[0],stateID.tau2crit[x.tau])]+coefs+temp[0]+' + '
						chk += temp[1]
		# Add to list
		Msub.append(val[:-3])
		Mchecks.append([*set(chk)])
	return Msub,Mchecks

def simplify(formula_dictionary:dict[str,str]) -> dict[str,str]:
	steps:dict[str,str] = {}
	step_counter = 1

	# Find the first occurrence of an inner expression
	pattern = r'\(([^()]+)\)'  # Match innermost parentheses
	for var,expression in formula_dictionary.items():
		while re.search(pattern, expression):
			match = re.search(pattern, expression)
			inner_exp = match.group(1)
			exp_end = expression[match.end():]

			# Filter for expressions that have leading functions
			if expression[:match.start()][-3:] == 'int' or expression[:match.start()][-3:] == 'exp':
				inner_exp = f'{expression[:match.start()][-3:]}({inner_exp})'
				exp_start = expression[:match.start()][:-3]
			else: exp_start = expression[:match.start()]

			# If value inside parenthesis is already completely described, then remove parenthesis
			if inner_exp[0] == 'x' and inner_exp[1:].isnumeric():
				var_name = inner_exp
			elif inner_exp[:3] == 'DR[' and inner_exp[3:-1].isnumeric() and inner_exp[-1] == ']':
				var_name = inner_exp
			elif inner_exp[:2] == 'v[' and inner_exp[2:-1].isnumeric() and inner_exp[-1] == ']':
				var_name = inner_exp
			elif inner_exp[:2] == 'X[' and inner_exp[2:-1].isnumeric() and inner_exp[-1] == ']':
				var_name = inner_exp
			elif inner_exp[:3] == 'VI[' and inner_exp[3:-1].isnumeric() and inner_exp[-1] == ']':
				var_name = inner_exp
			elif inner_exp in steps.keys():
				var_name = steps[inner_exp]
			else:
				var_name = f'x{step_counter}'
				step_counter += 1
				steps[inner_exp] = var_name
			expression = exp_start + var_name + exp_end
		if expression in steps.keys(): # If the equation has already been calculated 
			steps[steps[expression]] = var # Point to that solution
		else: steps[expression] = var 
	# Construct the output
	return steps

def assemble_junction_groups(stateID:StateID,y:list[list[int]],interval_idx:int) -> tuple[list[int],list[int],list[int],list[int],list[int],list[int]]:
	mature_negative:list[int] = []
	mature_positive:list[int] = []
	fixed_negative:list[int] = []
	fixed_positive:list[int] = []
	pseudo_negative:list[int] = []
	pseudo_positive:list[int] = []
	active_pseudos = set(stateID.pseudoCov[interval_idx])

	for k in y[0]+y[1]:
		if k in stateID.nascentAddCov[interval_idx]: fixed_negative.append(k)
		elif k in stateID.matureAddCov[interval_idx]: mature_negative.append(k)
		elif stateID.state2pseudo.get(k) in active_pseudos: pseudo_negative.append(k)
		# Otherwise, states are cleaved and not mature, so discarded
	for k in y[2]:
		if k in stateID.nascentAddCov[interval_idx]: fixed_positive.append(k)
		elif k in stateID.matureAddCov[interval_idx]: mature_positive.append(k)
		elif stateID.state2pseudo.get(k) in active_pseudos: pseudo_positive.append(k)
		# Otherwise, states are cleaved and not mature, so discarded

	return mature_negative,mature_positive,fixed_negative,fixed_positive,pseudo_negative,pseudo_positive

def write_junction_calc(stateID:StateID,y:list[list[int]],interval_idx:int,suffix:str,indent:str,steady_state:bool,terminal:bool=False) -> str:
	cache_tau = f't{interval_idx}{suffix}'
	cache_c = f'c{interval_idx}{suffix}'
	out:list[str] = []
	if len(y[0]+y[1]+y[2]) == 0:
		return f'{indent}out[i] = np.nan\n'

	out.append(f'{indent}if {cache_tau} != tau[n]:\n')
	out.append(f'{indent}\t{cache_tau} = tau[n]\n')

	if terminal:
		if steady_state:
			unspliced_terms = [f'ssP{stateID.state2pseudo[k]}(Gs,vn,v,critTau,{cache_tau},d,VI,DR)' for k in y[0]+y[1]]
			spliced_terms = [f'ssP{stateID.state2pseudo[k]}(Gs,vn,v,critTau,{cache_tau},d,VI,DR)' for k in y[2]]
		else:
			unspliced_terms = [f'P{stateID.state2pseudo[k]}(G,vn,v,critTau,time,{cache_tau},VI,DR)' for k in y[0]+y[1]]
			spliced_terms = [f'P{stateID.state2pseudo[k]}(G,vn,v,critTau,time,{cache_tau},VI,DR)' for k in y[2]]
	else:
		mature_negative,mature_positive,fixed_negative,fixed_positive,pseudo_negative,pseudo_positive = assemble_junction_groups(stateID,y,interval_idx)
		for k in sorted(set(fixed_negative+fixed_positive)):
			if steady_state:
				out.append(f'{indent}\tif np.isnan(fixed_states[{k}]):fixed_states[{k}] = ssN{k}(Gs,vn,v,critTau,d,VI,DR)\n')
			else:
				out.append(f'{indent}\tif np.isnan(fixed_states[{k}]):fixed_states[{k}] = N{k}(G,vn,v,critTau,time,VI,DR)\n')
		for k in sorted(set(mature_negative+mature_positive)):
			out.append(f'{indent}\tif np.isnan(fixed_states[{k}]):fixed_states[{k}] = M{k}(v,d,VI,DR)*mature\n')

		unspliced_terms = [f'fixed_states[{k}]' for k in fixed_negative+mature_negative]
		spliced_terms = [f'fixed_states[{k}]' for k in fixed_positive+mature_positive]
		if steady_state:
			unspliced_terms.extend(f'ssP{stateID.state2pseudo[k]}(Gs,vn,v,critTau,{cache_tau},d,VI,DR)' for k in pseudo_negative)
			spliced_terms.extend(f'ssP{stateID.state2pseudo[k]}(Gs,vn,v,critTau,{cache_tau},d,VI,DR)' for k in pseudo_positive)
		else:
			unspliced_terms.extend(f'P{k}(G,vn,v,critTau,time,{cache_tau},VI,DR)' for k in pseudo_negative)
			spliced_terms.extend(f'P{k}(G,vn,v,critTau,time,{cache_tau},VI,DR)' for k in pseudo_positive)

	out.append(f'{indent}\tunspliced = {"+".join(unspliced_terms) or "0.0"}\n')
	out.append(f'{indent}\tspliced = {"+".join(spliced_terms) or "0.0"}\n')
	out.append(f'{indent}\ttotal = spliced + unspliced\n')
	out.append(f'{indent}\tif total <= 0: {cache_c} = np.nan\n')
	out.append(f'{indent}\telse: {cache_c} = spliced/total\n')
	out.append(f'{indent}out[i] = {cache_c}\n')
	return ''.join(out)

def state2module(stateID:StateID,function_dir:Path,fullDocumentation:bool=False,allFunctions:bool=True, intermediate_steps:bool=True) -> None:
	""" State2module converts StateID into a file with the completed equations as rolled out separate njit functions
	flags: fullDocumentation - print abstract forms of all state functions
	"""
	# Solve for StateProb
	stateProb = StateProbability(stateID.Vmat,stateID.Veye)
	# Solve for StateFun
	stateFun = StateIntegrate(stateID.dr,stateID.Vmat,stateID.Veye)
	# Solve for Pseudostaets
	pseudoFun = pseudoStateIntegrate(stateID.pseudoExt,stateID.pMat,stateID.pVeye)
	# Convert solutions into strings
	Nsub,Nsteady,Nabs,DR_dictionary,DR_list,DRAbs,zeroError,Nchecks = state2string(stateID,stateFun,stateProb) # N_explicit, DR_abstract, N_abstract
	Psub,Psteady,pseudoZeroError,Pchecks = pseudo2string(stateID,pseudoFun,stateProb,DR_dictionary)
	Xsub,Xsteady,termZeroError,Xchecks = term2string(stateID,stateFun,stateProb,DR_dictionary)
	Msub,Mchecks = mRNAfraction2string(stateID,stateFun,DR_dictionary)

	# Create File
	function_dir.mkdir(parents=True,exist_ok=True)
	file = open(function_dir/f'{stateID.ID}.py','w')

	# Write variables from StateID
	file.write(f'### State ID {stateID.ID}\n')

	# Initialize 
	file.write('# Initialize \n')
	file.write('from math import exp\n')
	file.write('import numpy as np\n')
	file.write('from numba import njit\n')

	file.write('\n')

	# Write list of all variables:
	passingVars = 'G,vn,v,critTau'
	tag = '@njit(cache=True)\n'

	# Write documentation
	file.write('"""')
	file.write('### Variables: \n')
	file.write('# Lambdas \n')
	file.write('vn  - initiation rate \n')
	file.write('v0  - DRB release rate \n')
	file.write('vi  - ith splicing/cleavage rate. Splicing rates are ordered by J (with J0_0 as v1). Clevage rates are then added by site (v(C0) < v(C1) \n')
	file.write('VIi - sum of lambdas from ith row/column of the identity matrix of Vmat \n\n')

	file.write('# Time \n')
	file.write('di  - ith delta interval (used in exponentials of probabilities) \n')
	file.write('### States \n')
	for i in range(len(stateID.eventKey)):
		file.write(f'N{i} - {stateID.eventKey[i]}\n')
	file.write('# PseudoStates \n')
	n_pseudo = len(Psub)
	for i in range(len(stateID.pseudoEvents)):
		file.write(f'P{i} (N{stateID.pseudoExt[i][0]}-N{stateID.pseudoExt[i][1]}) - {stateID.pseudoEvents[i]}\n')
	counter = deepcopy(n_pseudo)
	for i in stateID.terminal_states:
		file.write(f'P{counter} (N{i}-) - {stateID.eventKey[i]}x\n')
		counter += 1
	if fullDocumentation:
		file.write('\n')
		file.write('### State Connections \n')
		file.write('# [parent, child, critical tau] \n')
		for i in range(len(stateID.dr)):
			file.write(f'{[stateID.dr[i][0],stateID.dr[i][1],stateID.tau2crit[stateID.dr[i][2]]]}\n')
		file.write('# [parent, child, Lambda_i (vi)] \n')
		for i in range(len(stateID.Vlist)):
			file.write(f'{stateID.Vlist[i]}\n')
		file.write('\n')

		# Abstract forms of equations
		file.write('### Equations\n')
		if fullDocumentation:
			file.write('# Values from coefficient matrix for dr(t)\n')
			for i in DRAbs:
				file.write(f'DR[{i}] ={DRAbs[i]}\n')
			file.write('# Unsubstituted functions\n')
			file.write('\n')
			for i in range(len(Nabs)):
				file.write(f'N{i} = {Nabs[i]}\n')
	file.write('"""\n') #close documentation
	
	file.write('# Calculate variables \n')
	file.write(tag)
	file.write('def calculateVI(v):\n')
	file.write(f'\tVI = np.zeros({len(stateID.Veye)})\n')
	for i in range(len(stateID.Veye)):
		if len(stateID.Veye[i]) > 0:
			temp = f'\tVI[{i}]='
			temp2 = ''
			for j in stateID.Veye[i]:
				temp2 += f'v[{j}]+'
			temp += temp2[:-1] + '\n'
			file.write(temp)
	file.write('\treturn VI \n')

	# Calculate delta
	file.write(tag)
	file.write('def calculateDelta(critTau):\n')

	n_tau = max(np.transpose(stateID.dr)[2])+1
	file.write(f'\td = np.zeros({n_tau})\n')
	for i in range(1,n_tau):
		file.write(f'\td[{i}]= critTau[{stateID.tau2crit[i]}]-critTau[{stateID.tau2crit[i-1]}]\n')
	file.write('\treturn d\n')
	file.write('\n')

	file.write(tag)
	file.write('def calculateDR(v,VI,critTau):\n')
	file.write('\td = calculateDelta(critTau)\n')
	file.write(f'\tDR = np.zeros({len(DR_list)})\n')
	if intermediate_steps:
		for y,x in simplify({f'DR[{i}]':x for i,x in enumerate(DR_list) if len(x)>0}).items():
			file.write(f'\t{x} = {y}\n')
	else:
		for i in range(len(DR_list)):
			if len(DR_list[i]) > 0:
				file.write(f'\tDR[{i}] = {DR_list[i]}\n')
	file.write('\treturn DR\n')
	file.write('\n')
	
	# Add logic check for divide by zero
	zeroError += pseudoZeroError
	zeroError = [*set(zeroError)]
	file.write('# Divide by Zero Check \n')
	file.write(tag)
	file.write('def zeroCheck(v,minVal=10**-20):\n')
	file.write('\tVI = calculateVI(v)\n')
	temp = '\treturn '
	if len(zeroError) < 1:
		file.write('True\n')
	else:
		for i in range(len(zeroError)):
			temp += f'(abs({zeroError[i]})>minVal) and '
		file.write(temp[:-5]+'\n')
	file.write('\n')

	# Write Functions for each state
	file.write('# Functions \n')
	for i in range(len(Nsub)):
		if not allFunctions:
			if i not in set(x for y in stateID.nascentAddCov for x in y):
				continue
		file.write(tag)
		#file.write('	\n')
		file.write(f'def N{i}({passingVars},t,VI,DR):\n')
		for x in Nchecks[i]:
			file.write(f'\t{x}\n')
		if intermediate_steps:
			for z,y in simplify({"output":Nsub[i]}).items():
				if y == 'output': break
				file.write(f'\t{y} = {z}\n')
			file.write(f"\treturn {z}")
		else: file.write(f'\treturn {Nsub[i]}')
		file.write('\n')
	file.write('\n')

	# Write Steady State Functions
	file.write('# Steady State Functions \n')
	for i in range(len(Nsub)):
		if not allFunctions:
			if i not in set(x for y in stateID.nascentAddCov for x in y):
				continue
		file.write(tag)
		file.write(f'def ssN{i}({passingVars},d,VI,DR):\n')
		if Nsteady[i] == '': #Skip states without a steady state
			file.write('\treturn 0')
		else:
			if intermediate_steps:
				for z,y in simplify({"output":Nsteady[i]}).items():
					if y == 'output': break
					file.write(f'\t{y} = {z}\n')
				file.write(f"\treturn {z}")
			else:
				file.write(f'\treturn {Nsteady[i]}')
		file.write('\n')
	file.write('\n')
		
	# Write mRNA fractional coverage:
	file.write('# mRNA Fractional Coverage Functions\n')
	for i in range(len(Msub)):
		file.write(tag)
		file.write(f'def M{stateID.mRNA[i]}(v,d,VI,DR):\n')
		if intermediate_steps:
			for z,y in simplify({"output":Msub[i]}).items():
				if y == 'output': break
				file.write(f'\t{y} = {z}\n')
			file.write(f"\treturn {z}")
		else: file.write(f'\treturn {Msub[i]}')
		file.write('\n')
	file.write('\n')

	### PSEUDO-STATES ###
	file.write('# PseudoStates \n')
	for i in range(len(Psub)):
		file.write(tag)
		file.write(f'def P{i}({passingVars},t,tau,VI,DR):\n')
		for x in Pchecks[i]:
			file.write(f'	{x}\n')
		if intermediate_steps:
			for z,y in simplify({"output":Psub[i]}).items():
				if y == 'output': break
				file.write(f'\t{y} = {z}\n')
			file.write(f"\treturn {z}")
		else: file.write(f'\treturn {Psub[i]}')
		file.write('\n')
	
	for i in range(len(Xsub)):
		file.write(tag)
		file.write(f'def P{i+n_pseudo}({passingVars},t,tau,VI,DR):\n')
		for x in Xchecks[i]:
			file.write(f'	{x}\n')
		if intermediate_steps:
			for z,y in simplify({"output":Xsub[i]}).items():
				if y == 'output': continue
				file.write(f'\t{y} = {z}\n')
			file.write(f"\treturn {z}")
		else: file.write(f'\treturn {Xsub[i]}')
		file.write('\n')
	file.write('\n')

	file.write('# Steady State PseudoStates \n')
	for i in range(len(Psteady)):
		file.write(tag)
		file.write(f'def ssP{i}({passingVars},tau,d,VI,DR):\n')
		if intermediate_steps:
			for z,y in simplify({"output":Psteady[i]}).items():
				if y == 'output': continue
				file.write(f'\t{y} = {z}\n')
			file.write(f"\treturn {z}")
		else:file.write(f'\treturn {Psteady[i]}')
		file.write('\n')
	
	for i in range(len(Xsteady)):
		file.write(tag)
		file.write(f'def ssP{i+n_pseudo}({passingVars},tau,d,VI,DR):\n')
		if intermediate_steps:
			for z,y in simplify({"output":Xsteady[i]}).items():
				if y == 'output': continue
				file.write(f'\t{y} = {z}\n')
			file.write(f"\treturn {z}")
		else:file.write(f'\treturn {Xsteady[i]}')
		file.write('\n')
	file.write('\n')

	# Write junction functions
	for j,jctrep in stateID.junctReport.items():
		relaxed_jctrep = stateID.junctReportRelaxed[j]
		jct_stop_idx = stateID.jctStopIdx[j]
		file.write('\n'+tag)
		file.write(f'def {j}(pos,tau,critN,Gs,G,vn,v,d,VI,DR,mature,time,spliceout_distance=-1):\n')
		file.write('\tcritTau = tau[critN]\n')
		file.write('\tout = np.zeros(len(pos))\n')
		for i in range(len(stateID.covIntervals)+1):
			file.write(f'\tt{i} = np.nan\n\tc{i} = np.nan\n')
			if jctrep[i] != relaxed_jctrep[i]:
				file.write(f'\tt{i}r = np.nan\n\tc{i}r = np.nan\n')
		file.write(f'\tfixed_states=np.ones({len(stateID.eventKey)})*np.nan\n')
		file.write('\tif np.isinf(time):\n')
		file.write('\t\tfor i,n in enumerate(pos):\n')
		file.write('\t\t\tif n < critN[0]:\n\t\t\t\tout[i] = np.nan\n')
		for i,y in enumerate(jctrep[:-1]):
			relaxed_y = relaxed_jctrep[i]
			file.write(f'\t\t\telif n < critN[{i+1}]:\n')
			if y == relaxed_y:
				file.write(write_junction_calc(stateID,y,i,'','\t\t\t\t',True))
			else:
				file.write(f'\t\t\t\tif 0 <= n - critN[{jct_stop_idx}] <= spliceout_distance:\n')
				file.write(write_junction_calc(stateID,relaxed_y,i,'r','\t\t\t\t\t',True))
				file.write('\t\t\t\telse:\n')
				file.write(write_junction_calc(stateID,y,i,'','\t\t\t\t\t',True))
		
		# Add terminal window
		y = jctrep[-1]
		relaxed_y = relaxed_jctrep[-1]
		i = len(stateID.covIntervals) 
		file.write(f'\t\t\telse:\n')
		if y == relaxed_y:
			file.write(write_junction_calc(stateID,y,i,'','\t\t\t\t',True,True))
		else:
			file.write(f'\t\t\t\tif 0 <= n - critN[{jct_stop_idx}] <= spliceout_distance:\n')
			file.write(write_junction_calc(stateID,relaxed_y,i,'r','\t\t\t\t\t',True,True))
			file.write('\t\t\t\telse:\n')
			file.write(write_junction_calc(stateID,y,i,'','\t\t\t\t\t',True,True))


		# Handle drb released states
		file.write('\telse:\n')
		file.write('\t\tfor i,n in enumerate(pos):\n')
		file.write('\t\t\tif n < critN[0]:\n\t\t\t\tout[i] = np.nan\n')
		for i,y in enumerate(jctrep[:-1]):
			relaxed_y = relaxed_jctrep[i]
			file.write(f'\t\t\telif n < critN[{i+1}]:\n')
			if y == relaxed_y:
				file.write(write_junction_calc(stateID,y,i,'','\t\t\t\t',False))
			else:
				file.write(f'\t\t\t\tif 0 <= n - critN[{jct_stop_idx}] <= spliceout_distance:\n')
				file.write(write_junction_calc(stateID,relaxed_y,i,'r','\t\t\t\t\t',False))
				file.write('\t\t\t\telse:\n')
				file.write(write_junction_calc(stateID,y,i,'','\t\t\t\t\t',False))
		
		# Add terminal window
		y = jctrep[-1]
		relaxed_y = relaxed_jctrep[-1]
		i = len(stateID.covIntervals) 
		file.write(f'\t\t\telse:\n')
		if y == relaxed_y:
			file.write(write_junction_calc(stateID,y,i,'','\t\t\t\t',False,True))
		else:
			file.write(f'\t\t\t\tif 0 <= n - critN[{jct_stop_idx}] <= spliceout_distance:\n')
			file.write(write_junction_calc(stateID,relaxed_y,i,'r','\t\t\t\t\t',False,True))
			file.write('\t\t\t\telse:\n')
			file.write(write_junction_calc(stateID,y,i,'','\t\t\t\t\t',False,True))
		file.write('\treturn out')


	# Write coverage function
	file.write(f'\n\n{tag}')
	file.write(f'def coverage(pos,tau,critN,Gs,G,vn,v,d,VI,DR,mature,time):\n')
	file.write('\tcritTau=tau[critN]\n')
	file.write('\tout=np.zeros(len(pos))\n')
	file.write(f'\tfixed_states=np.ones({len(stateID.eventKey)})*np.nan\n')
	for i in range(len(stateID.covIntervals)):
		file.write(f'\tf{i} = np.nan\n')
	for i in range(len(stateID.covIntervals)+1):
		file.write(f'\tt{i} = np.nan\n')
		file.write(f'\tc{i} = np.nan\n')
	file.write('\tif np.isinf(time):\n')
	file.write('\t\tfor i,n in enumerate(pos):\n')
	file.write('\t\t\tif n < critN[0]: out[i] = 0\n')
	for i,c in enumerate(stateID.covIntervals):
		file.write(f'\t\t\telif n < critN[{i+1}]:\n')
		file.write(f'\t\t\t\tif t{i} != tau[n]:\n')
		file.write(f'\t\t\t\t\tt{i} = tau[n]\n')
		file.write(f'\t\t\t\t\tif np.isnan(f{i}):\n')
		for j in stateID.nascentAddCov[i]:
			file.write(f'\t\t\t\t\t\tif np.isnan(fixed_states[{j}]):fixed_states[{j}] = ssN{j}(Gs,vn,v,critTau,d,VI,DR)\n')
		for j in stateID.matureAddCov[i]:
			file.write(f'\t\t\t\t\t\tif np.isnan(fixed_states[{j}]):fixed_states[{j}] = M{j}(v,d,VI,DR)*mature\n')
		fixed_state_idx = stateID.nascentAddCov[i]+stateID.matureAddCov[i]
		if len(fixed_state_idx) == 0:
			file.write(f'\t\t\t\t\t\tf{i} = 0\n')
		else:
			file.write(f'\t\t\t\t\t\tf{i} = {'+'.join(f"fixed_states[{j}]" for j in fixed_state_idx)}\n')
		pseudos = ''.join(f' + ssP{j}(Gs,vn,v,critTau,t{i},d,VI,DR)' for j in stateID.pseudoCov[i])
		file.write(f'\t\t\t\t\tc{i} = f{i}{pseudos}\n')
		file.write(f'\t\t\t\tout[i] = c{i}\n')
	file.write(f'\t\t\telse:\n')
	terminal_idx = len(stateID.covIntervals)
	file.write(f'\t\t\t\tif t{terminal_idx} != tau[n]:\n')
	file.write(f'\t\t\t\t\tt{terminal_idx} = tau[n]\n')
	pseudos = ' + '.join(f'ssP{j+n_pseudo}(Gs,vn,v,critTau,t{terminal_idx},d,VI,DR)' for j in range(len(Xsteady)))
	file.write(f'\t\t\t\t\tc{terminal_idx} = {pseudos or "0.0"}\n')
	file.write(f'\t\t\t\tout[i] = c{terminal_idx}\n')

	file.write('\telse:\n')
	file.write('\t\tfor i,n in enumerate(pos):\n')
	file.write('\t\t\tif n < critN[0]: out[i] = 0\n')
	for i,c in enumerate(stateID.covIntervals):
		file.write(f'\t\t\telif n < critN[{i+1}]:\n')
		file.write(f'\t\t\t\tif t{i} != tau[n]:\n')
		file.write(f'\t\t\t\t\tt{i} = tau[n]\n')
		file.write(f'\t\t\t\t\tif np.isnan(f{i}):\n')
		for j in stateID.nascentAddCov[i]:
			file.write(f'\t\t\t\t\t\tif np.isnan(fixed_states[{j}]):fixed_states[{j}] = N{j}(G,vn,v,critTau,time,VI,DR)\n')
		for j in stateID.matureAddCov[i]:
			file.write(f'\t\t\t\t\t\tif np.isnan(fixed_states[{j}]):fixed_states[{j}] = M{j}(v,d,VI,DR)*mature\n')
		fixed_state_idx = stateID.nascentAddCov[i]+stateID.matureAddCov[i]
		if len(fixed_state_idx) == 0:
			file.write(f'\t\t\t\t\t\tf{i} = 0\n')
		else:
			file.write(f'\t\t\t\t\t\tf{i} = {'+'.join(f"fixed_states[{j}]" for j in fixed_state_idx)}\n')

		pseudos = ''.join(f' + P{j}(G,vn,v,critTau,time,t{i},VI,DR)' for j in stateID.pseudoCov[i])
		file.write(f'\t\t\t\t\tc{i} = f{i}{pseudos}\n')
		file.write(f'\t\t\t\tout[i] = c{i}\n')
	file.write(f'\t\t\telse:\n')
	terminal_idx = len(stateID.covIntervals)
	file.write(f'\t\t\t\tif t{terminal_idx} != tau[n]:\n')
	file.write(f'\t\t\t\t\tt{terminal_idx} = tau[n]\n')
	pseudos = ' + '.join(f'P{j+n_pseudo}(G,vn,v,critTau,time,t{terminal_idx},VI,DR)' for j in range(len(Xsteady)))
	file.write(f'\t\t\t\t\tc{terminal_idx} = {pseudos or "0.0"}\n')
	file.write(f'\t\t\t\tout[i] = c{terminal_idx}\n')
	file.write('\treturn out')

	file.close()
