from matplotlib import pyplot as plt
def style(size=12):
    plt.style.use('default');plt.rcParams.update({'font.family':'Arial','font.sans-serif':['Arial','DejaVu Sans'],'font.size':size,'axes.labelsize':size+1,'axes.titlesize':size+1,'xtick.labelsize':size,'ytick.labelsize':size,'legend.fontsize':size-1,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'grid.linewidth':.6,'mathtext.fontset':'dejavusans','pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
