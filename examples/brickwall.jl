using QuKitCore

"""Two nearest-neighbor CX layers. The angles match the part2 benchmark."""
function brickwall(n)
    c = Circuit(n)
    for j in 1:n
        add!(c,RY(pi*j/(n+1)),j)
    end
    for start in 1:2, j in start:2:n-1
        add!(c,CX(),j,j+1)
    end
    for j in 1:n
        add!(c,RZ(pi*(2j-1)/(2n+1)),j)
        add!(c,RY(pi*(n-j+1)/(n+2)),j)
    end
    c
end
