### SKaTER State Function Subs
# A module with functions to generate the functions for SKaTER calculations

from copy import deepcopy

def probSub(probList,Veye,Vmat,delta,pseudoEnter = False,pseudoExit = False):
	"""probSub takes the probabilities from a list of probability connections and converts it into a mathematical string"""
	# Check length of probList
	if len(probList) == 0:
		# No length->no lambda exits->what entered must leave
		return '1'
	if len(probList) == 1: #only 1 term
		# This means P is holding the probability of not leaving the current state
		# P = exp(-1*delta*sum(Veye))
		if pseudoEnter:
			probString = 'exp(-(tau-critTau['+str(delta)+'])*('
		elif pseudoExit:
			probString = 'exp(-(critTau['+str(delta)+']-tau)*('
		else:
			probString = 'exp(-d['+str(delta)+']*('
		# get lambda from Veye
		temp = ''
		for i in Veye[probList[0]]: #already checked that probList has only 1 element
			temp += 'v[' + str(i) +']+'
		probString += temp[:-1] + '))'
		return probString
	
	# Check for mutually exclusive paths
	if len(set(Veye[probList[-2]]) - set(Veye[probList[-1]]))> 1:
		probString = '(v[' + str(Vmat[probList[-2],probList[-1]]) + ']/('
		temp = ''
		for i in set(Veye[probList[-2]]) - set(Veye[probList[-1]]):
			temp += 'v[' + str(i) + ']+'
		probString += temp[:-1] + '))*'
	else:
		probString = ''
	
	# Add term for all events that occured (or mutually exclusive) during d
	if pseudoEnter:
		probString += '((1-exp(-(tau-critTau['+str(delta)+'])*('
	elif pseudoExit:
		probString += '((1-exp(-(critTau['+str(delta)+']-tau)*('
	else:
		probString += '((1-exp(-d['+str(delta)+']*('
	temp = ''
	for i in set(Veye[probList[0]]) - set(Veye[probList[-1]]):
		temp += 'v[' + str(i) + ']+'
	probString += temp[:-1] +')))'
	
	# Add term for independent events that did not occur
	if len(Veye[probList[-1]]) > 0: 
		# only need to add term if there are more terms remaining in Veye
		if pseudoEnter:
			probString += '*exp(-(tau-critTau[' + str(delta) + '])*('
		elif pseudoExit:
			probString += '*exp(-(critTau[' + str(delta) + ']-tau)*('
		else:
			probString += '*exp(-d[' + str(delta) + ']*('
		temp = ''
		for i in Veye[probList[-1]]:
			temp += 'v[' + str(i) + ']+'
		probString += temp[:-1] + '))'
	
	# If probList is a single lambda event, we do not need to account for paths
	if len(probList) == 2:
		probString += ')'
		return probString
	
	# Otherwise, need to multiply by weight of taking this particular path
	temp = ''
	for i in range(len(probList)-1):
		# Add term to avoid unecessary fractions:
		if len(set(Veye[probList[i]]) - set(Veye[probList[-1]])-set([Vmat[probList[i],probList[i+1]]])) == 0:
			continue # Vmat was the only term to leave, so would be *(vi/vi)
		temp += '*(v[' + str(Vmat[probList[i],probList[i+1]]) + ']/('
		temp2 = ''
		for j in set(Veye[probList[i]]) - set(Veye[probList[-1]]):
			temp2 +='v[' + str(j) + ']+'
		temp += temp2[:-1] + '))'
	probString += temp

	# Now, Subtract component probabilities
	temp = ''
	for i in range(2,len(probList)):
		# Loop through all paths
		temp = '-' + probSub(probList[:i],Veye,Vmat,delta,pseudoEnter,pseudoExit)
		# Multiply by fraction of that path that would have ended up in this state
		if i == len(probList)-1:
			# This is to avoid a 0/0 term
			break
		temp2 = ''
		for j in range(i,len(probList)-1):
			temp2 += '(v[' + str(Vmat[probList[j-1],probList[j]]) +']/('
			temp3 = ''
			for k in set(Veye[probList[j]])-set(Veye[probList[-1]]): #Check this line
				temp3 += 'v[' + str(k) + ']+'
			temp2 += temp3[:-1] + '))*'
		temp = temp2[:-1]
	probString += temp + ')'
	return probString

def cSub(jumpList):
	"""cSub performs substitutions for the constant C in funSub 
	localV is imported as jumpList"""
	assert isinstance(jumpList,list) # Check to make sure jumpList is a list
	#zeroError = []
	if len(jumpList) == 0: # C0
		return 'G*(vn-v[0])'
	
	output = 'G*vn'
	temp = ''
	# Divide by all states
	for i in jumpList:
		temp += 'VI[' + str(i) + ']*'
		#zeroError.append('VI['+str(i)+']')
	output += '/('+temp[:-1]+')'

	# Subtract all previous states, starting with vb
	output += '-('+cSub([]) + ')/('
	temp = ''
	for i in jumpList:
		temp += '(VI[' + str(i) +']-v[0])*'
		#zeroError.append('VI['+str(i)+']-vb')
	output += temp[:-1] + ')'
	for i in range(1,len(jumpList)):
		temp = '('+cSub(jumpList[:i]) +')'
		temp2 = '/('
		for j in jumpList[i:]:
			temp2 +='(VI['+str(j)+']-VI['+str(jumpList[i-1])+'])*'
			#zeroError.append('VI['+str(j)+']-VI['+str(jumpList[i-1])+']')
		temp += temp2[:-1] + ')'
		output += '-'+ temp
	# Return solution
	return output

def funSub(funComp,tau2crit,pseudo=False):
	"""funSub takes the integrated components of stateFun and converts it into a mathemtatical string"""
	zeroError = []
	checks = []
	if pseudo:
		conversion = deepcopy(funComp.convertVI)
		localV = [conversion[i] for i in funComp.v]
	else:
		localV = deepcopy(funComp.v)
	# Split by type of funComp
	if not funComp.conn[2]: #dy = f(x)
		# Add first part of equation
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString = 'chkT*(G*vn*(t-tau)'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString = 'chk'+ str(tau2crit[funComp.tau])+'*(G*vn*(t-critTau[' + str(tau2crit[funComp.tau])+'])'

		# Solve direct integration of dr(t) separately
		if len(localV) == 1:
			if funComp.pseudoCheck:
				checks.append('chkT = int(t>tau)')
				compString += '-((' + cSub([]) + ')/v[0])*(1-exp(-v[0]*chkT*(t-tau))))'
			else:
				checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
				compString += '-((' + cSub([]) + ')/v[0])*(1-exp(-v[0]*chk'+str(tau2crit[funComp.tau])+'*(t-critTau[' + str(tau2crit[funComp.tau]) +']))))'
			#zeroError.append('vb')
			return compString,zeroError,checks
		else:
			temp = ''
			for i in localV[:-1]:
				temp += 'VI[' + str(i) +']*'
				#zeroError.append('VI['+str(i)+']')
			compString += '/(' + temp[:-1] + ')'
		# Solve all other States
		# Subtract DRB release term
		compString += '-(('+cSub([])+')'
		temp = '/(v[0]*'
		#zeroError.append('vb')
		for i in localV[:-1]:
			temp += '(VI[' + str(i) + ']-v[0])*'
			zeroError.append('VI['+str(i)+']-v[0]')
		
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString += temp[:-1] + '))*(1-exp(-v[0]*chkT*(t-tau)))'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString += temp[:-1] + '))*(1-exp(-v[0]*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+'])))'

		# Subtract second part of equation
		for i in range(1,len(localV)-1):
			temp = '(('+cSub(localV[:i]) + ')'
			temp2 = '/(VI['+str(localV[i-1])+']*'
			#zeroError.append('VI['+str(localV[i-1])+']')
			for j in localV[i:-1]:
				temp2 += '(VI['+str(j)+']-VI['+str(localV[i-1])+'])*'
				zeroError.append('VI['+str(j)+']-VI['+str(localV[i-1])+']')
			
			if funComp.pseudoCheck:
				checks.append('chkT = int(t>tau)')
				temp += temp2[:-1] + '))*(1-exp(-VI['+str(localV[i-1])+']*chkT*(t-tau)))'
			else:
				checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
				temp += temp2[:-1] + '))*(1-exp(-VI['+str(localV[i-1])+']*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+'])))'
			
			compString += '-'+ temp
		
		# Subtract third part of equation
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString += '-((' + cSub(localV[:-1]) +')/VI['+str(localV[-2])+'])*(1-exp(-VI['+str(localV[-2])+']*chkT*(t-tau))))'
			#zeroError.append('VI['+str(localV[-2])+']')
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString += '-((' + cSub(localV[:-1]) +')/VI['+str(localV[-2])+'])*(1-exp(-VI['+str(localV[-2])+']*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+']))))'
			#zeroError.append('VI['+str(localV[-2])+']')

	else:
		assert funComp.conn[2]
		# Add first part of equation
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString = 'chkT*(G*vn'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString = 'chk'+str(tau2crit[funComp.tau])+'*(G*vn'
		temp = ''
		for i in localV:
			temp += 'VI[' + str(i) +']*'
			#zeroError.append('VI['+str(i)+']')
		compString += '/(' + temp[:-1] + ')'

		# Subtract DRB release term
		compString += '-(('+cSub([])+')'
		temp = '/('
		for i in localV:
			temp += '(VI[' + str(i) + ']-v[0])*'
			zeroError.append('VI['+str(i)+']-v[0]')
		
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString += temp[:-1] + '))*exp(-v[0]*chkT*(t-tau))'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString += temp[:-1] + '))*exp(-v[0]*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+']))'

		# Subtract second part of equation
		for i in range(1,len(localV)):
			temp = '(('+cSub(localV[:i]) + ')'
			temp2 = '/('
			for j in localV[i:]:
				temp2 += '(VI['+str(j)+']-VI['+str(localV[i-1])+'])*'
				zeroError.append('VI['+str(j)+']-VI['+str(localV[i-1])+']')
			
			if funComp.pseudoCheck:
				checks.append('chkT = int(t>tau)')
				temp += temp2[:-1] + '))*exp(-VI['+str(localV[i-1])+']*chkT*(t-tau))'
			else:
				checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
				temp += temp2[:-1] + '))*exp(-VI['+str(localV[i-1])+']*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+']))'
			compString += '-'+ temp
		
		# Subtract third part of equation
		if funComp.pseudoCheck:
			checks.append('chkT = int(t>tau)')
			compString += '-(' + cSub(localV) +')*exp(-VI['+str(localV[-1])+']*chkT*(t-tau)))'
		else:
			checks.append('chk'+str(tau2crit[funComp.tau])+' = int(t > critTau['+str(tau2crit[funComp.tau])+'])')
			compString += '-(' + cSub(localV) +')*exp(-VI['+str(localV[-1])+']*chk'+str(tau2crit[funComp.tau])+'*(t-critTau['+str(tau2crit[funComp.tau])+'])))'
	checks = [*set(checks)]
	checks.sort()
	# Output final result
	return (compString,zeroError,checks)

def cSubSteadyState(jumpList,forM=False):
	"""cSub performs substitutions for the constant C in funSub 
	localV is imported as jumpList"""
	if forM: output = '1'
	else: output = 'G*vn'

	if len(jumpList) == 0: return output #C0
	
	temp = ''
	# Divide by all states
	for i in jumpList:
		temp += 'VI[' + str(i) + ']*'
	output += '/('+temp[:-1]+')'
	
	# Subtract all states
	for i in range(1,len(jumpList)):
		temp = '('+cSubSteadyState(jumpList[:i],forM) +')'
		temp2 = '/('
		for j in jumpList[i:]:
			temp2 +='(VI['+str(j)+']-VI['+str(jumpList[i-1])+'])*'
		temp += temp2[:-1] + ')'
		output += '-'+ temp
	# Return solution
	return output


def funSubSteadyState(funComp,tau2crit,pseudo=False,forM = False):
	""" A function to calculate steady state """
	zeroError=[]
	if pseudo:
		localV = [funComp.convertVI[i] for i in funComp.v]
	else:
		localV = deepcopy(funComp.v)
	if forM:
		base = '1'
	else:
		base = 'G*vn'

	if (not funComp.conn[2]) and (funComp.conn[1] or funComp.conn[0]): #dy = f(x)
		# there are exits/entrances by extension
		# Add first part of equation
		if funComp.pseudoCheck: #entering
			compString = '(('+base+'*(critTau[' + str(tau2crit[funComp.tau])+']-tau))'
		#elif pseudo: #exiting
		#	compString = '((G*vn*(tau-critTau' + str(funComp.tau-1)+'))'
		else:
			compString = '(('+base+'*d[' + str(funComp.tau+1)+'])'

		# Solve direct integration of dr(t) separately
		if len(localV) == 1:
			return compString + ')',zeroError
		else:
			temp = ''
			for i in localV[:-1]:
				temp += 'VI[' + str(i) +']*'
				#zeroError.append('VI['+str(i)+']')
			compString += '/(' + temp[:-1] + ')'
		# Solve all other States
		# Subtract second part of equation
		for i in range(1,len(localV)-1):
			temp = '(('+cSubSteadyState(localV[:i],forM) + ')'
			temp2 = '/(VI['+str(localV[i-1])+']*'
			#zeroError.append('VI['+str(localV[i-1])+']')
			for j in localV[i:-1]:
				temp2 += '(VI['+str(j)+']-VI['+str(localV[i-1])+'])*'
				zeroError.append('VI['+str(j)+']-VI['+str(localV[i-1])+']')
			if funComp.pseudoCheck:
				temp += temp2[:-1] + '))*(1-exp(-VI['+str(localV[i-1])+']*(critTau['+str(tau2crit[funComp.tau])+']-tau)))'
			#elif pseudo:
			#	temp += temp2[:-1] + '))*(1-exp(-VI'+str(localV[i-1])+'*(tau-critTau'+str(funComp.tau-1)+')))'
			else:
				temp += temp2[:-1] + '))*(1-exp(-VI['+str(localV[i-1])+']*d['+str(funComp.tau+1)+']))'
			compString += '-'+ temp
		
		# Subtract third part of equation
		if funComp.pseudoCheck:
			compString += '-((' + cSubSteadyState(localV[:-1],forM) +')/VI['+str(localV[-2])+'])*(1-exp(-VI['+str(localV[-2])+']*(critTau['+str(tau2crit[funComp.tau])+']-tau))))'
		#elif pseudo:
		#	compString += '-((' + cSubSteadyState(localV[:-1]) +')/VI'+str(localV[-2])+')*(1-exp(-VI'+str(localV[-2])+'*(tau-critTau'+str(funComp.tau-1)+'))))'
		else:
			compString += '-((' + cSubSteadyState(localV[:-1],forM) +')/VI['+str(localV[-2])+'])*(1-exp(-VI['+str(localV[-2])+']*d['+str(funComp.tau+1)+'])))'
		#zeroError.append('VI['+str(localV[-2])+']')

	elif funComp.conn[1]: # there are exiting states by extension
		assert funComp.conn[2] #dy = -vy + f(x) (should have already caught all states)
		compString = '('+base+'/('
		temp = ''
		for i in localV:
			temp += 'VI['+str(i) + ']*'
			#zeroError.append('VI['+str(i) + ']')
		compString += temp[:-1]+')'

		# Subtract second part of equation
		for i in range(1,len(localV)):
			temp = '(('+cSubSteadyState(localV[:i],forM) + ')'
			temp2 = '/('
			for j in localV[i:]:
				temp2 += '(VI['+str(j)+']-VI['+str(localV[i-1])+'])*'
				zeroError.append('VI['+str(j)+']-VI['+str(localV[i-1])+']')
			if funComp.pseudoCheck:
				temp += temp2[:-1] + '))*exp(-VI['+str(localV[i-1])+']*(critTau['+str(tau2crit[funComp.tau])+']-tau))'
			#elif pseudo:
			#	temp += temp2[:-1] + '))*exp(-VI'+str(localV[i-1])+'*(tau-critTau'+str(funComp.tau-1)+'))'
			else:
				temp += temp2[:-1] + '))*exp(-VI['+str(localV[i-1])+']*d['+str(funComp.tau+1)+'])'
			compString += '-'+ temp
		
		# Subtract third part of equation
		if funComp.pseudoCheck:
			compString += '-(' + cSubSteadyState(localV,forM) +')*exp(-VI['+str(localV[-1])+']*(critTau['+str(tau2crit[funComp.tau])+']-tau)))'
		#elif pseudo:
		#	compString += '-(' + cSubSteadyState(localV) +')*exp(-VI'+str(localV[-1])+'*(tau-critTau'+str(funComp.tau-1)+')))'
		else:
			compString += '-(' + cSubSteadyState(localV,forM) +')*exp(-VI['+str(localV[-1])+']*d['+str(funComp.tau+1)+']))'

	elif funComp.conn[0]:
		assert not funComp.conn[1] #already removed states with extension
		assert funComp.conn[2] #dy = -vy + f(x)
		compString = '('+base+'/('
		temp = ''
		for i in localV:
			temp += 'VI['+str(i) + ']*'
			#zeroError.append('VI['+str(i)+']')
		compString += temp[:-1]+'))'

	elif funComp.conn[2] and not (funComp.conn[0] or funComp.conn[1]):
		# mRNA with remaining splicing events
		compString = '('+base+'/('
		temp = ''
		for i in localV:
			temp += 'VI['+str(i) + ']*'
			#zeroError.append('VI['+str(i)+']')
		compString += temp[:-1]+'))'

	else:
		# mature mRNA
		assert not (funComp.conn[0] or funComp.conn[1] or funComp.conn[2])
		compString = '0'

	return compString,zeroError